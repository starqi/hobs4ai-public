from typing import Final
from sentence_transformers import SentenceTransformer, CrossEncoder
import torch.nn.functional as F
import torch
from .utils import get_device_name

from ..util.constants import CROSS_ENCODER_MODEL, VECTORIZATION_MODEL

# Put print/logging in parent class so it can be disabled
class Similarity:
    cross_encoder: Final[CrossEncoder]
    vectorization_model: Final[SentenceTransformer]

    def __init__(self):
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device=get_device_name())
        self.vectorization_model = SentenceTransformer(VECTORIZATION_MODEL)

    def get_cosine_similarity(self, input: str | torch.Tensor, response: str | torch.Tensor) -> float:
        input_embedding = self.vectorization_model.encode(input) if isinstance(input, str) else input
        response_embedding = self.vectorization_model.encode(response) if isinstance(response, str) else response
        cosine_similarity = F.cosine_similarity(
            torch.tensor(input_embedding), 
            torch.tensor(response_embedding), 
            dim=0
        )
        return float(cosine_similarity.item())  # Convert tensor to float

    def get_similarity(self, input: str, response: str) -> float:
        """
        Multiple cross and bi to only care when certain, otherwise quadratic fall off.
        Deals with random BS scores when the score is low.
        When the two disagree, it also falls off, notably a 'hello' response to any text.
        See `sim_test.py`.
        """

        cross_score = self.cross_encoder.predict([[input, response]])
        # Ensure the score is a float (it might be a numpy array with a single value)
        # Expect 0-1 output
        cross_score = float(cross_score[0])
        
        bi_score = self.get_cosine_similarity(input, response)
        # Reminder: high dimensional space -> unlikely negatives, everything orthogonal 
        bi_score = max(0.0, bi_score)
        
        return cross_score * bi_score

    def get_similarity_antiloop(
        self,
        curr_contextualized_input: str,
        input: str,
        response: str) -> tuple[float, float]:

        """
        `get_similarity` but for techniques where it generates segment by segment doing a similarity comparison. 
        Want similar topics but completely reject copy-paste like loops, which deceive with a high similarity. 
        The caller should reject if "m" is low enough.
        See sim_test.py for examples.
        Similarity is done against original prompt/input to answer the original question.
        Antiloop is done against everything, including newly generated text.
        Do not treat adjusted similarity the same as similarity, only against other antiloop similarities. 

        Returns:
            Tuple: adjusted similarity, antiloop multiplier
        """

        # Only need to handle egregious cases, which this simple approach will do that, no NLP,
        # looping/repetition usually has same stop words and exact same words
        m = 1.0 - get_simple_word_percentage_of_response_in_input(curr_contextualized_input, response)
        s = self.get_similarity(input, response)
        return s * m, m

def get_simple_word_percentage_of_response_in_input(input: str, response: str) -> float:
    # Both inputs blank -> 1.0
    i = set([a.lower() for a in input.split(' ')])
    # NO SET, score scales with # of word repetitions
    r = [a.lower() for a in response.split(' ')]
    return len([w for w in r if w in i]) / len(r)

