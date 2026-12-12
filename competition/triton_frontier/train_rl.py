"""Register the deferred Triton grader and audited Halo GRPO trainer."""

from competition.triton_frontier.rl_trainer import TritonFrontierEnvironment, TritonFrontierTrainer
from halo.entrypoints.script import with_distributed_teardown
from halo.environments.registry import register_environment
from scripts.training.grpo import environmental

register_environment("triton_frontier", lambda config: TritonFrontierEnvironment(**config))
environmental.DistributedAsyncEnvironmentalGRPOTrainer = TritonFrontierTrainer


if __name__ == "__main__":
    with_distributed_teardown(environmental.main)()
