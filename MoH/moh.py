import copy
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from omegaconf import DictConfig
from problems.tsp_gls.dataset_selection import load_eval_dataset
from tqdm import tqdm
from utils.behavior import (
    EvaluationIdentity,
    code_digest,
    descriptor_from_dict,
    parse_behavior,
)
from utils.behavior_population import BehaviorPopulation
from utils.checkpoint import export_checkpoint, redacted_config
from utils.generated_improver import GeneratedImprover
from utils.llm_client.base import BaseClient
from utils.population import Pop
from utils.run_logger import RunLogger
from utils.utils import (
    clean_code,
    extract_code,
    extract_idea,
    find_txt_block,
    match_number,
    read_file_as_str,
)

logger = logging.getLogger(__name__)
# os.environ["CUDA_VISIBLE_DEVICES"] = "1"


class MoH:
    """
    Meta-optimizer of Heuristics.
    """

    def __init__(
        self,
        cfg: DictConfig,           # Hydra config 
        root_dir: str,             
        heu_llm: BaseClient,       # base LLM client 
        meta_llm: BaseClient | None = None,  # separate LLM for meta-level
    ) -> None:
        self.cfg = cfg
        self.root_dir = root_dir
        self.heu_llm = heu_llm
        self.meta_llm = meta_llm or heu_llm

        self.iteration = cfg.n_iterations
        self.best_improver = None
        self.meta_utility_val = None

        self.problem_name = cfg.problem.problem_name
        self.subtask_list = [f"{self.problem_name}-{s}" for s in cfg.problem.problem_size]
        self.size_weights = np.array(cfg.problem.problem_size, dtype=float) # size list

        identities = {}
        for task, size in zip(self.subtask_list, cfg.problem.problem_size, strict=True):
            _, indices, path = load_eval_dataset(root_dir, int(size), "val", cfg.get("seed", 0))
            identities[task] = EvaluationIdentity(
                int(size), "val", hashlib.sha256(path.read_bytes()).hexdigest(),
                tuple(indices), cfg.get("seed", 0),
                tuple({"workers": min(8, len(indices), os.cpu_count() or 1),
                       "instance_timeout": int(cfg.timeout), "time_limit": 20,
                       "iteration_limit": 1000, "perturbation_moves": 1}.items()),
            )
        self.subtask_pop = BehaviorPopulation(
            identities, cfg.pop_size, cfg.get("population", {}).get("diversity_fraction", 0.3))
        self._behavior_registry = {}
        self.improver_pop = Pop(["meta-optimizer"], cfg.pop_size)

        # Eval call budget: per-subtask × N, null/-1 = unlimited
        max_calls = getattr(cfg, 'max_eval_calls', None)
        if max_calls and max_calls > 0:
            self.max_eval_calls = max_calls * len(self.subtask_list)
        else:
            self.max_eval_calls = None
        self._total_eval_calls = 0

        # Centralized I/O manager
        self.run_logger = RunLogger()

        self.init_prompts()
        self.init_meta_improver()

    # =========================================================================
    # Initialization 
    # =========================================================================

    def init_prompts(self):
        # meta-level prompts
        self.meta_prompts = read_file_as_str(
            os.path.join(self.root_dir, "prompts", "meta", "desc.txt")
        )

        # subtask prompts
        prompt_dir = os.path.join(self.root_dir, "prompts", self.problem_name)
        self.subtask_form = read_file_as_str(os.path.join(prompt_dir, "desc.txt"))
        self.task_description = read_file_as_str(os.path.join(prompt_dir, "task.txt"))
        self.subtask_direction = read_file_as_str(os.path.join(prompt_dir, "plan.txt"))

        # else
        self.system_check_prompt = read_file_as_str(
            os.path.join(self.root_dir, "prompts", "helper", "check_iter.txt")
        )

    def init_meta_improver(self):
        self.improver_str = read_file_as_str(
            os.path.join(self.root_dir, "problems", "meta", "seed_algorithm.py")
        )
        self.algorithm_to_improve = self.improver_str

    # =========================================================================
    # Task-level evaluation via subprocess
    # exec(algorithm_str, globals()) in utility()
    # =========================================================================

    def _run_code(self, algorithm_str: str, problem_type: str, mode: str, stdout_path: str, *, result_path: str) -> subprocess.Popen:
        # Run-local heuristic file; never overwrite shared problems/<name>/gpt.py.
        # Write exactly the evaluated bytes so the result's code_sha256 matches
        # the parent-side behavior descriptor digest.
        safe_task = problem_type.replace("-", "_")
        heuristic_path = os.path.join(
            self.run_logger.dirs["logs"],
            f"heuristic_iter{getattr(self, '_cur_iter', -1)}_{safe_task}_{mode}.py",
        )
        with open(heuristic_path, 'w', encoding="utf-8", newline="") as f:
            f.write(algorithm_str)

        eval_path = os.path.join(self.root_dir, "problems", self.problem_name, "eval.py")
        problem_size = int(problem_type.split("-")[-1])
        with open(stdout_path, 'w', encoding="utf-8") as f:
            f.write("# ===== Heuristic Code =====\n")
            f.write(algorithm_str)
            f.write("\n# ===== Eval Output =====\n")
            f.flush()
            process = subprocess.Popen(
                [sys.executable, '-u', eval_path, str(problem_size), self.root_dir, mode,
                 str(self.cfg.timeout), str(getattr(self.cfg, "seed", 0)),
                 "--heuristic-path", heuristic_path,
                 "--result-path", str(result_path)],
                stdout=f, stderr=f
            )
        return process


    def evaluate_heuristic(self, algorithm_str: str, problem_type: str, mode: str = "val") -> float:
        if mode != "val" or problem_type not in self.subtask_pop.identities:
            raise ValueError("Heuristic admission requires a configured validation task")
        if not algorithm_str:
            logger.info(f"algorithm_str is {algorithm_str!r}, returning")
            return 1e6
        if "random" in algorithm_str:
            logger.info("random is used in algorithm")
            return 1e6
        if len(algorithm_str) < 30:
            logger.info("algorithm_str is too short")
            return 1e6

        if self.max_eval_calls is not None and self._total_eval_calls >= self.max_eval_calls:
            logger.info(
                "Eval budget exhausted (%s); returning sentinel without subprocess",
                self.max_eval_calls,
            )
            return 1e6

        self._total_eval_calls += 1
        if self.max_eval_calls:
            logger.info(f"Eval call: {self._total_eval_calls}/{self.max_eval_calls}")
        # two-level counter: per-subtask eval index within current iteration
        eval_key = (self._cur_iter, problem_type)
        if not hasattr(self, '_eval_counters'):
            self._eval_counters = {}
        self._eval_counters[eval_key] = self._eval_counters.get(eval_key, 0) + 1
        subtask_idx = self.subtask_list.index(problem_type) if problem_type in self.subtask_list else 0
        stdout_path = os.path.join(
            self.run_logger.dirs["logs"],
            f"eval_iter{self._cur_iter}_s{subtask_idx}_e{self._eval_counters[eval_key]}_{mode}.txt"
        )

        result_dir = Path(tempfile.mkdtemp(prefix="behavior-", dir=self.run_logger.dirs["logs"]))
        result_path = result_dir / "result.json"
        try:
            process = self._run_code(algorithm_str, problem_type, mode, stdout_path,
                                     result_path=str(result_path))
        except Exception as e:
            logger.warning(f"_run_code failed: {e}")
            return 1e6

        try:
            process.communicate(timeout=self.cfg.timeout * 10)  
        except subprocess.TimeoutExpired:
            logger.warning(f"Evaluation timed out for {problem_type} mode={mode}")
            process.kill()
            process.communicate()
            return 1e6

        try:
            if process.returncode != 0:
                raise ValueError("Evaluator exited unsuccessfully")
            payload = json.loads(result_path.read_text())
            behavior = parse_behavior(payload, expected=self.subtask_pop.identities[problem_type],
                                      code_sha256=code_digest(algorithm_str))
            canonical = clean_code(algorithm_str)
            key = (problem_type, code_digest(canonical))
            # Keep first measurement for a canonical candidate within this run.
            recorded = self._behavior_registry.setdefault(
                key, {"behavior": behavior, "raw_code_sha256": code_digest(algorithm_str)})
            behavior = recorded["behavior"]
            self.subtask_pop.admit(problem_type, "evaluated", canonical, behavior)
            return behavior.mean_gap_pct
        except (OSError, ValueError, TypeError, SyntaxError) as error:
            logger.warning("Invalid candidate evaluation: %s", error)
            return 1e6

    def _ensure_measured_candidate(self, task, code, idea):
        key = (task, code_digest(clean_code(code)))
        if key not in self._behavior_registry:
            self.evaluate_heuristic(code, task)
        recorded = self._behavior_registry.get(key)
        if recorded is None:
            return None
        behavior = recorded["behavior"]
        self.subtask_pop.admit(task, idea, code, behavior)
        return behavior

    # =========================================================================
    # Seed generation  
    # =========================================================================

    def generate_directions(self, problem, size, cur_direction=None, seed=False, solution=None):
        """← from version_iclr/meta/secret_utility.py: generate_directions()"""
        import json
        directions = []
        task_description = self.task_description

        if seed:
            extra_info = "" if cur_direction is None else \
                f"Do not make it the same with previous generated directions: {cur_direction}."
            message = f'''The problem is {problem} with corresponding size {size}. \
                According to the task description:{task_description} Provide several high-level directions for generating the seed prompt, each aimed at minimizing the utility as a result. \
                {extra_info} Format your response as a JSON codeblock below:
                    {{
                    "direction": [
                        {{"content": "Your first piece of direction suggestion here."}},
                        {{"content": "Your second piece of direction suggestion here."}},
                        {{"content": "Your third piece of direction suggestion here."}},
                        ...
                        {{"content": "Your last direction suggestion here."}}
                    ]
                    }}'''
        else:
            solution_str = solution["best_sol"]
            solution_util = solution["utility"]
            subtask_direction = self.subtask_direction
            message = f"The task is: {task_description}. Given current solution {solution_str} with utility {solution_util}. {subtask_direction}"

        expertise = "You are an expert in the domain of optimization heuristics and combinatorial optimization problems. Your task is to design heuristics that can effectively solve optimization problems."
        new_directions = self.heu_llm.prompt(expertise, message, 0.7)
        json_file = extract_code(new_directions) if new_directions else None
        data = None
        if json_file:
            try:
                data = json.loads(json_file)
            except (json.JSONDecodeError, UnicodeDecodeError, ValueError, TypeError) as e:
                logger.warning(f"Failed to parse JSON: {e}, retrying...")
                new_message = f"There is an exception {e} while parsing the json file {json_file}, please check the json file and return a correct one."
                expert = "You are an expert in finding coding errors and debugging."
                new_directions = self.heu_llm.prompt(expert, new_message, 0.7)
                json_file = extract_code(new_directions) if new_directions else None
                if json_file:
                    try:
                        data = json.loads(json_file)
                    except (json.JSONDecodeError, UnicodeDecodeError, ValueError, TypeError) as err:
                        logger.warning(f"Failed to parse retried JSON: {err}")

        if data and isinstance(data, dict) and "direction" in data and isinstance(data["direction"], list):
            for item in data["direction"]:
                if isinstance(item, dict) and "content" in item:
                    directions.append(item["content"])
        return directions

    def generate_seed_algorithm(self, formula_str, prob_type, threshold, t=0.7):
        problem = prob_type.split("-")[0]
        size = prob_type.split("-")[1]
        cur_direction = []
        cur_pop_size = self.subtask_pop.get_subtask_size(prob_type)
        target_size = min(5, self.cfg.pop_size)
        max_rounds = int(getattr(self.cfg, "seed_max_attempts", 15))
        directions_per_round = 5
        rounds = 0

        while cur_pop_size < target_size:
            if rounds >= max_rounds:
                if cur_pop_size == 0:
                    raise RuntimeError(
                        f"generate_seed_algorithm produced no valid seeds for {prob_type} "
                        f"after {max_rounds} rounds"
                    )
                logger.warning(
                    "Seed generation for %s stopped at %d/%d valid seeds after %d rounds",
                    prob_type, cur_pop_size, target_size, max_rounds,
                )
                break
            rounds += 1
            directions = self.generate_directions(problem, size, cur_direction, seed=True)
            for idx in range(min(len(directions), directions_per_round)):
                role = "You are an expert in the domain of optimization heuristics and combinatorial optimization problems. Your task is to design heuristics that can effectively solve optimization problems."
                message = f"""Write a function that will implement a Python algorithm to solve a problem as well as possible.
            The optimization problem is {problem} and the size you should focus on is {size}.
            The output function is formatted as follows:
            ```python
            {formula_str}
            ```
            You should develop the algorithm that follows the direction: {directions[idx]},  \
            First, describe your new algorithm and main steps in one sentence. The description must be inside a brace. \
            Then, provide a Python function that implements the algorithm. \
            """
                utility_score = 1e6
                response_str = self.heu_llm.prompt(role, message, temperature=t)
                try:
                    algorithm_str = extract_code(response_str)
                    idea_str = extract_idea(response_str)
                    algorithm_str = clean_code(algorithm_str)
                    utility_score = self.evaluate_heuristic(algorithm_str, prob_type, mode="val")
                    if utility_score < threshold:
                        self._ensure_measured_candidate(prob_type, algorithm_str, idea_str)
                    cur_pop_size = self.subtask_pop.get_subtask_size(prob_type)
                    if cur_pop_size >= target_size:
                        break
                except Exception as e:
                    logger.warning(f"Utility failed: {e}")
                    logger.debug(traceback.format_exc())
            cur_direction += directions[:directions_per_round]
            cur_pop_size = self.subtask_pop.get_subtask_size(prob_type)

        return self.subtask_pop.get_random_solution(prob_type)

    def _get_threshold(self, subtask):
        """Get threshold for a subtask from cfg."""
        size_key = int(subtask.split("-")[-1])
        return self.cfg.problem.threshold.get(
            size_key, self.cfg.problem.threshold.get(str(size_key), 6)
        )

    def _solution_path(self, subtask):
        filename = f"solution_{subtask}.json"
        if getattr(self.cfg, "isolate_base_solutions", False):
            base_dir = os.path.join(self.run_logger.output_dir, "base_solutions")
            os.makedirs(base_dir, exist_ok=True)
            return os.path.join(base_dir, filename)
        return os.path.join(self.root_dir, "problems", self.problem_name, filename)

    def read_base_algorithm(self, subtask):
        solution_path = Path(self._solution_path(subtask))
        if solution_path.exists():
            try:
                stat = solution_path.stat()
                logger.info(
                    "read_base_algorithm %s from %s (size=%d bytes, mtime=%s)",
                    subtask, solution_path, stat.st_size, stat.st_mtime,
                )
            except OSError:
                pass
        if self.subtask_pop.get_subtask_size(subtask) == 0 and solution_path.exists():
            try:
                self.subtask_pop.load_subtask_from_file(subtask, solution_path)
                for entry in self.subtask_pop.get_population(subtask):
                    self._behavior_registry[(subtask, entry["code_sha256"])] = {
                        "behavior": descriptor_from_dict(entry["behavior"]),
                        "raw_code_sha256": code_digest(entry["best_sol"]),
                    }
            except (ValueError, TypeError) as error:
                logger.info("Reevaluating legacy/mismatched population: %s", error)
                entries = json.loads(solution_path.read_text())
                if isinstance(entries, list):
                    for entry in entries:
                        if isinstance(entry, dict) and isinstance(entry.get("best_sol"), str):
                            self.evaluate_heuristic(entry["best_sol"], subtask)
        if self.subtask_pop.get_subtask_size(subtask) < min(3, self.cfg.pop_size):
            self.generate_seed_algorithm(self.subtask_form, subtask, self._get_threshold(subtask))
        self.subtask_pop.save_subtask_to_file(subtask, solution_path)
        return self.subtask_pop.get_random_solution(subtask)

    # =========================================================================
    # Meta-level evaluation 
    # =========================================================================

    def _make_subtask_utility(self, subtask):
        def utility(algorithm_str, idea=None, problem_type=None):
            problem_type = problem_type or subtask
            if problem_type != subtask:
                raise ValueError("Utility task mismatch")
            return self.evaluate_heuristic(algorithm_str, problem_type, mode="val")
        return utility

    def get_improver(self, improve_str, subtask_str, subtask):
        try:
            subtask_pop_copy = copy.deepcopy(self.subtask_pop)
            utility = self._make_subtask_utility(subtask)
            improver = GeneratedImprover(improve_str, self._optimizer_timeout(), getattr(self.cfg, "seed", 0))
            evaluations_before = self._total_eval_calls
            new_idea, improved_algorithm_str, _supplied_utility = improver(
                subtask_pop_copy, utility, self.heu_llm, subtask_str, subtask
            )
            evaluation_count = self._total_eval_calls - evaluations_before
            logger.info("Optimizer on %s: %d new heuristic evaluations", subtask, evaluation_count)
            if evaluation_count == 0:
                logger.warning("Optimizer on %s returned without evaluating a new heuristic", subtask)
            measured = self._ensure_measured_candidate(subtask, improved_algorithm_str, new_idea)
            if measured is None:
                raise ValueError("Returned heuristic has no valid measured behavior")
            return new_idea, improved_algorithm_str, measured.mean_gap_pct
        except Exception as e:
            logger.warning(f"get_improver failed: {e}")
            logger.debug(traceback.format_exc())
            return e

    def meta_utility(self, improve_str: str, idea: str, task: str = None):
        if not improve_str:
            logger.info(f"improve_str is {improve_str!r}, returning")
            return 1e6

        # Save candidate improver code
        self.run_logger.save_candidate_improver(improve_str, idea)

        try:
            compile(improve_str, "<candidate_improver>", "exec")
        except (SyntaxError, TypeError, ValueError) as e:
            logger.warning(f"Invalid improver code: {e}")
            return 1e6

        if "language_model.prompt" not in improve_str and "language_model.prompt_batch" not in improve_str:
            logger.info("No language model prompt in improve_str, returning")
            self.run_logger.save_candidate_improver(improve_str, idea + " [rejected: no prompting step]")
            return 1e6

        result = self.meta_llm.prompt(
            "You will act as a professional coder and analyze a given function provided as a string.",
            self.system_check_prompt + improve_str
        )
        iterations = match_number(find_txt_block(result))
        if isinstance(iterations, int):
            if int(iterations) > 10:
                logger.info("Too many iterations, returning")
                self.run_logger.save_candidate_improver(improve_str, idea + f" [rejected: {iterations} iterations]")
                return 1e6

        n_tests = len(self.subtask_list)
        utility_vals = []
        improved_algorithm_strs = []
        idea_list = []

        for test_idx in tqdm(range(n_tests)):
            self.read_base_algorithm(self.subtask_list[test_idx])

            result = self.get_improver(improve_str, self.subtask_form, self.subtask_list[test_idx])
            if isinstance(result, Exception):
                return 1e6
            else:
                idea_r, improved_algorithm_str, new_utility_val = result
                if improved_algorithm_str == "":
                    return 1e6

            improved_algorithm_strs.append(improved_algorithm_str)
            utility_vals.append(new_utility_val)
            idea_list.append(idea_r)

        # Save subtask populations to solution path (isolated or shared)
        for i in range(n_tests):
            solution_path = self._solution_path(self.subtask_list[i])
            self.subtask_pop.save_subtask_to_file(self.subtask_list[i], solution_path)

        if not (len(improved_algorithm_strs) == len(utility_vals) == len(self.size_weights) == len(idea_list) == n_tests):
            logger.warning(f"Length mismatch: strs={len(improved_algorithm_strs)}, vals={len(utility_vals)}, weights={len(self.size_weights)}")
            return 1e6

        # Log validation results
        for test_idx, improved_algorithm_str in enumerate(improved_algorithm_strs):
            if not improved_algorithm_str:
                return 1e6
            logger.info(f"val utility on size {self.subtask_list[test_idx]}: {utility_vals[test_idx]}")
            self.run_logger.log_utility(
                self._cur_iter, self.subtask_list[test_idx], utility_vals[test_idx]
            )

        # Weighted utility computation
        if sum(self.size_weights) > 0:
            expected_utility_val = sum(w * v for w, v in zip(self.size_weights, utility_vals)) / sum(self.size_weights)
        else:
            expected_utility_val = 1e6

        logger.info(f"meta_utility: val={expected_utility_val}")

        # Save candidate with final utility annotation
        self.run_logger.save_candidate_improver(improve_str, idea, utility=expected_utility_val)

        # Update improver population
        self.improver_pop.save_solution("meta-optimizer", idea, improve_str, expected_utility_val)

        return expected_utility_val

    def _optimizer_timeout(self):
        return getattr(self.cfg, "optimizer_timeout", 3600)

    # =========================================================================
    # Core optimization loop 
    # =========================================================================

    def get_seed(self):
        self._cur_iter = -1  # used by meta_utility for logging
        idea = "seed optimizer"
        self.meta_utility_val = self.meta_utility(self.improver_str, idea)
        self.improver_pop.save_solution("meta-optimizer", idea, self.improver_str, self.meta_utility_val)
        self.run_logger.save_improver_pop(self.improver_pop, "pre")
        self.run_logger.save_subtask_pop(self.subtask_pop, "pre")

    def try_improvement(self, improve_algorithm_func, previous_algo):
        """← from version_iclr/meta_optimizer.py: try_improvement()"""
        improvement_successful = False
        new_algorithm_str = None
        try:
            improver_pop_copy = copy.deepcopy(self.improver_pop)
            new_idea, new_algorithm_str, new_utility = improve_algorithm_func(
                improver_pop_copy,
                self.meta_utility,
                self.meta_llm,     
                self.meta_prompts,
                "meta-optimizer",
            )
            if new_utility is None or not math.isfinite(new_utility) or new_utility < 0:
                raise ValueError("Utility must be finite and nonnegative")
            if not new_algorithm_str:
                raise ValueError("Candidate code is empty")
            if clean_code(new_algorithm_str) == clean_code(self.improver_str):
                logger.info("Optimizer unchanged; keeping previous optimizer")
                return False, new_algorithm_str, previous_algo
            if self.meta_utility_val is not None and new_utility >= self.meta_utility_val:
                logger.info("Optimizer did not improve utility: %s >= %s", new_utility, self.meta_utility_val)
                return False, new_algorithm_str, previous_algo

            # Validate module loading in a child before replacing a working optimizer.
            compile(new_algorithm_str, "<candidate_improver>", "exec")
            candidate_improver = GeneratedImprover(
                new_algorithm_str, self._optimizer_timeout(), getattr(self.cfg, "seed", 0),
            )
            candidate_improver.validate()

            self.improver_pop.save_solution("meta-optimizer", new_idea, new_algorithm_str, new_utility)
            improvement_successful = True
            improve_algorithm_func = candidate_improver

            self.meta_utility_val = new_utility
            self.improver_str = new_algorithm_str

        except Exception as e:
            logger.warning(f"Improvement failed: {e}")
            improve_algorithm_func = previous_algo

        return improvement_successful, new_algorithm_str, improve_algorithm_func

    def _provider_budget_exhausted(self) -> str | None:
        for name in ("heu_llm", "meta_llm"):
            client = getattr(self, name, None)
            if client is None:
                continue
            budget = getattr(client, "budget", None)
            if budget is None:
                base = getattr(client, "base", None)
                budget = getattr(base, "budget", None) if base is not None else None
            if budget is not None and budget.exhausted_reason:
                return budget.exhausted_reason
        return None

    def run_meta_optimizer(self):
        self.get_seed()

        from problems.meta.seed_algorithm_improved import (
            improve_algorithm as first_improver,
        )
        improver = first_improver
        previous_algorithm = improver

        stop_reason = None
        for cur_iter in range(self.iteration):
            self._cur_iter = cur_iter
            logger.info(f"Start iteration {cur_iter}")

            evaluations_before = self._total_eval_calls

            improvement_successful, new_algorithm_str, improver = self.try_improvement(improver, previous_algorithm)
            logger.info("Iteration %d: %d new heuristic evaluations", cur_iter,
                        self._total_eval_calls - evaluations_before)

            accepted = False
            if improvement_successful and new_algorithm_str:
                logger.info("Improvement successful")
                accepted = True
                self.improver_str = new_algorithm_str
                self.algorithm_to_improve = new_algorithm_str
                previous_algorithm = improver
            else:
                logger.info("Failed to improve algorithm, reverting to previous version")
                improver = previous_algorithm

            self.run_logger.log_meta_utility(cur_iter, self.meta_utility_val, accepted=accepted)
            self.run_logger.save_iteration(
                cur_iter, self.improver_pop, self.subtask_pop,
                improver_code=self.improver_str if accepted else None,
                improver_idea="" if not accepted else "accepted",
            )
            logger.info(f"Finish iteration {cur_iter}")

            if self.max_eval_calls and self._total_eval_calls >= self.max_eval_calls:
                stop_reason = f"max_eval_calls={self.max_eval_calls}"
                logger.info("Reached max utility calls (%s), stopping.", self.max_eval_calls)
                break

            provider_stop = self._provider_budget_exhausted()
            if provider_stop:
                stop_reason = f"provider_budget:{provider_stop}"
                logger.warning("Provider budget exhausted (%s), stopping without restart.", provider_stop)
                break

        logger.info("Finish all iterations (stop_reason=%s)", stop_reason)
        export_checkpoint(
            Path(self.run_logger.output_dir) / "checkpoint",
            self.improver_str,
            self.subtask_pop,
            {
                "training_sizes": list(self.cfg.problem.problem_size),
                "seed": getattr(self.cfg, "seed", 0),
                "source_run": self.run_logger.output_dir,
                "training_meta_utility": self.meta_utility_val,
                "population_policy": self.subtask_pop.policy_metadata(),
                "stop_reason": stop_reason,
                "eval_calls": self._total_eval_calls,
                "config": redacted_config(self.cfg),
            },
        )
