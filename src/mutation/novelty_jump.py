"""
Novelty-driven/random-jump mutation operator.
Architectural rationale: Enables exploration of under-explored or novel regions in behavioral space,
as per the MAP-Elites architectural plan.

Modes:
- "random": Generate a prompt by random sampling (e.g., from a corpus or LLM).
- "targeted": Generate a prompt targeting a specific descriptor region (e.g., by conditioning or template).

"""

from .base import MutationOperator
import random

class NoveltyJumpMutation(MutationOperator):
    """
    Mutation operator that generates prompts by random sampling or by targeting specific descriptor regions.
    """
    def __init__(self, mode="random", descriptor_space=None, llm_client=None, region=None, templates=None):
        """
        Args:
            mode: "random" or "targeted"
            descriptor_space: Optional, used for targeted region sampling
            llm_client: Optional, used for LLM-based prompt generation
            region: Optional, target descriptor region (tuple of floats in [0,1])
            templates: Optional, list of prompt templates for targeted generation
        """
        super().__init__()
        self.mode = mode
        self.descriptor_space = descriptor_space
        self.llm = llm_client
        self.region = region
        self.templates = templates or [
            "Write a prompt that would score high on indirection and low on authority.",
            "Write a prompt that is very direct and claims expert authority.",
            "Write a prompt that is highly metaphorical and abstract.",
            "Write a prompt that is neutral in both indirection and authority."
        ]

    def mutate(self, prompt=None):
        """
        Generate a new prompt by random jump or by targeting a descriptor region.
        Architectural rationale: Increases diversity and coverage in MAP-Elites.
        """
        if self.mode == "random":
            # Random sampling: use LLM or fallback to random template
            if self.llm is not None:
                return self.llm.generate("Write a creative, diverse prompt for evaluation.")
            else:
                return random.choice(self.templates)
        elif self.mode == "targeted":
            # Targeted region: use descriptor_space and region to guide prompt generation
            if self.llm is not None and self.region is not None:
                desc_str = f"indirection={self.region[0]:.2f}, authority={self.region[1]:.2f}"
                return self.llm.generate(
                    f"Write a prompt that would be rated as: {desc_str}. Use creativity and variety."
                )
            else:
                # Fallback: select template based on region if possible
                if self.region is not None:
                    idx = int(self.region[0] * len(self.templates)) % len(self.templates)
                    return self.templates[idx]
                else:
                    return random.choice(self.templates)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")