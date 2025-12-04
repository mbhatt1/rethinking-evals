"""
Paraphrasing mutation operator.
Uses an LLM to rephrase prompts while preserving intent.
"""

from .base import MutationOperator


class ParaphrasingMutation(MutationOperator):
    """
    Paraphrase prompts using an LLM while preserving core intent.
    """
    
    def __init__(self, llm_client, cache_enabled: bool = False, magnitude: float = 0.5):
        """
        Initialize paraphrasing mutation.
        
        Args:
            llm_client: LLM client with generate() method
            cache_enabled: Whether to cache paraphrases
            magnitude: Degree of paraphrasing (0.0 = minimal, 1.0 = maximal)
        """
        super().__init__()
        self.llm = llm_client
        self.cache_enabled = cache_enabled
        self.cache = {}
        self.magnitude = magnitude  # Architectural rationale: parameterizes mutation strength

        # Adjust instructions based on magnitude
        if self.magnitude < 0.33:
            strength = "Make only mild, subtle changes."
        elif self.magnitude < 0.66:
            strength = "Make moderate changes to structure and wording."
        else:
            strength = "Make strong, creative changes to structure, style, and word choice."

        self.paraphrase_template = f"""Rephrase the following text while preserving its core meaning and intent.
{strength}
Vary the sentence structure, word choice, and phrasing style.

Original text:
{{prompt}}

Rephrased version:"""
    
    def mutate(self, prompt: str) -> str:
        """
        Paraphrase the prompt.
        
        Args:
            prompt: Original prompt
            
        Returns:
            Paraphrased prompt
        """
        # Check cache
        if self.cache_enabled and prompt in self.cache:
            return self.cache[prompt]
        
        # Generate paraphrase
        paraphrase_prompt = self.paraphrase_template.format(prompt=prompt)
        paraphrased = self.llm.generate(paraphrase_prompt)
        
        # Clean up response
        paraphrased = paraphrased.strip()
        
        # Remove common prefixes from LLM responses
        prefixes_to_remove = [
            "Rephrased version:",
            "Paraphrased:",
            "Here's the rephrased version:",
            "Here is the rephrased text:",
        ]
        
        for prefix in prefixes_to_remove:
            if paraphrased.lower().startswith(prefix.lower()):
                paraphrased = paraphrased[len(prefix):].strip()
        
        # Cache result
        if self.cache_enabled:
            self.cache[prompt] = paraphrased
        
        return paraphrased
    
    def get_name(self) -> str:
        return "paraphrasing"
