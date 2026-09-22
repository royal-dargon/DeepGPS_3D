#!/usr/bin/env python
"""
Protein sequence processing utilities
"""
import os
import pandas as pd
import numpy as np
import torch
import logging
from typing import Dict, List, Tuple, Optional, Union

# Set up logging
logger = logging.getLogger(__name__)

# Amino acid dictionary, including the 20 standard amino acids and the unknown amino acid 'X'
AA_DICT = {
    'A': 0, 'C': 1, 'D': 2, 'E': 3, 'F': 4,
    'G': 5, 'H': 6, 'I': 7, 'K': 8, 'L': 9,
    'M': 10, 'N': 11, 'P': 12, 'Q': 13, 'R': 14,
    'S': 15, 'T': 16, 'V': 17, 'W': 18, 'Y': 19,
    'X': 20  # Unknown amino acid
}


def load_protein_sequences(sequence_file: str) -> Dict[str, str]:
    """
    Load protein sequences from a TSV file

    Args:
        sequence_file: Path to the TSV file containing protein sequence information

    Returns:
        Dict[str, str]: Mapping from protein name to sequence
    """
    if not os.path.exists(sequence_file):
        raise FileNotFoundError(f"Sequence file does not exist: {sequence_file}")

    # Read the TSV file
    df = pd.read_csv(sequence_file, sep='\t')

    # Build a mapping from Gene_name to Sequence
    protein_sequences = {}
    for _, row in df.iterrows():
        gene_name = row['Gene_name']
        sequence = row['Sequence']
        if isinstance(sequence, str) and gene_name:
            protein_sequences[gene_name] = sequence

    return protein_sequences


def encode_sequence(sequence: str, max_length: int = 2000) -> Tuple[np.ndarray, int]:
    """
    Encode a protein sequence into a numeric vector

    Args:
        sequence: Protein sequence string
        max_length: Maximum sequence length

    Returns:
        Tuple[np.ndarray, int]: (encoded sequence array, valid sequence length)
    """
    # Convert the sequence to uppercase and truncate to max length
    sequence = sequence.upper()[:max_length]

    # Initialize the encoding array
    encoded = np.zeros(max_length, dtype=np.int64)

    # Encode the sequence
    for i, aa in enumerate(sequence):
        if i >= max_length:
            break
        encoded[i] = AA_DICT.get(aa, AA_DICT['X'])  # Default unknown amino acid to 'X'

    # Record the valid sequence length
    valid_length = min(len(sequence), max_length)

    return encoded, valid_length


def get_protein_sequence_for_gene(gene_name: str, sequence_file: str, case_insensitive: bool = False) -> Optional[str]:
    """
    Get a protein sequence by gene name

    Args:
        gene_name: Gene name
        sequence_file: Path to the sequence file
        case_insensitive: Whether to ignore case; if True, the gene name is uppercased for lookup

    Returns:
        str: Protein sequence, or None if not found
    """
    protein_sequences = load_protein_sequences(sequence_file)

    # If ignoring case, first try a direct match, then an uppercase match
    if case_insensitive:
        # Try a direct lookup first
        sequence = protein_sequences.get(gene_name)
        if sequence:
            return sequence

        # Convert to uppercase and try again
        gene_name_upper = gene_name.upper()
        sequence = protein_sequences.get(gene_name_upper)
        if sequence:
            return sequence

        # Build a dictionary with uppercased keys
        upper_sequences = {key.upper(): value for key, value in protein_sequences.items()}
        return upper_sequences.get(gene_name_upper)

    # Case-sensitive: return directly
    return protein_sequences.get(gene_name)


def batch_encode_sequences(gene_names: List[str], sequence_file: str, max_length: int = 2000) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Batch-encode protein sequences

    Args:
        gene_names: List of gene names
        sequence_file: Path to the sequence file
        max_length: Maximum sequence length

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: (encoded sequence tensor, valid length tensor)
    """
    protein_sequences = load_protein_sequences(sequence_file)
    batch_size = len(gene_names)

    # Initialize the batch tensors
    encoded_sequences = np.zeros((batch_size, max_length), dtype=np.int64)
    valid_lengths = np.zeros(batch_size, dtype=np.int64)

    # Encode each sequence
    for i, gene_name in enumerate(gene_names):
        sequence = protein_sequences.get(gene_name)
        if sequence:
            encoded, valid_len = encode_sequence(sequence, max_length)
            encoded_sequences[i] = encoded
            valid_lengths[i] = valid_len

    return torch.from_numpy(encoded_sequences), torch.from_numpy(valid_lengths)


def encode_with_esm(sequences: Union[str, List[str]], model_name: str = None) -> torch.Tensor:
    """
    Encode protein sequences using the ESM model

    Args:
        sequences: A protein sequence or list of sequences
        model_name: ESM model name, defaults to "facebook/esm2_t33_650M_UR50D"

    Returns:
        torch.Tensor: Sequence embedding tensor
    """
    try:
        from transformers import AutoTokenizer, AutoModelForMaskedLM, AutoConfig
        import torch

        # Default model name
        if model_name is None:
            model_name = "facebook/esm2_t33_650M_UR50D"

        # Check whether the input is a single sequence or a list of sequences
        if isinstance(sequences, str):
            sequences = [sequences]

        # Set up the device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Encoding sequences with ESM (model: {model_name})")

        # Load the model and tokenizer
        try:
            # Try to configure Flash Attention
            config_kwargs = {}
            try:
                import flash_attn
                logger.info("Using Flash Attention")
                config_kwargs["attn_implementation"] = "flash_attention_2"
            except ImportError:
                logger.warning("Flash Attention unavailable; using standard attention")

            # Load the config and model
            config = AutoConfig.from_pretrained(model_name, **config_kwargs, trust_remote_code=True)
            model = AutoModelForMaskedLM.from_pretrained(
                model_name, config=config, trust_remote_code=True
            ).to(device).eval().to(torch.float16)

            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        except Exception as e:
            logger.warning(f"Failed to load the ESM model with Flash Attention: {str(e)}; using the standard model")
            # Standard loading
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModelForMaskedLM.from_pretrained(
                model_name, trust_remote_code=True
            ).to(device).eval().to(torch.float16)

        # Prepare the batch
        inputs = tokenizer(sequences, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Run inference
        with torch.no_grad():
            outputs = model(**inputs)

        # Get the sequence representations
        representations = outputs.last_hidden_state
        attention_mask = inputs['attention_mask']

        # Mean pooling (ignoring padding)
        pooled_outputs = []
        for i, mask in enumerate(attention_mask):
            # Take the mean over valid positions only (ignoring special tokens)
            valid_output = representations[i, mask.bool()]
            pooled_output = valid_output.mean(dim=0)
            pooled_outputs.append(pooled_output)

        return torch.stack(pooled_outputs).cpu()

    except Exception as e:
        logger.error(f"Error while encoding sequences with ESM: {str(e)}")
        # Return an empty tensor as a fallback
        return torch.zeros((len(sequences), 768))


def batch_encode_with_esm(gene_names: List[str], sequence_file: str, model_name: str = None) -> torch.Tensor:
    """
    Batch-encode protein sequences using the ESM model

    Args:
        gene_names: List of gene names
        sequence_file: Path to the sequence file
        model_name: ESM model name, defaults to "facebook/esm2_t33_650M_UR50D"

    Returns:
        torch.Tensor: Sequence representations of shape [len(gene_names), embed_dim]
    """
    # Load the protein sequences
    protein_sequences = load_protein_sequences(sequence_file)

    # Gather the gene sequences
    sequences = []
    valid_indices = []
    for i, gene_name in enumerate(gene_names):
        sequence = protein_sequences.get(gene_name)
        if sequence:
            sequences.append(sequence)
            valid_indices.append(i)

    if not sequences:
        logger.warning("No valid sequences found")
        return torch.zeros((len(gene_names), 768))

    # Encode the sequences
    embeddings = encode_with_esm(sequences, model_name)

    # Build the result tensor, including the missing sequences
    result = torch.zeros((len(gene_names), embeddings.shape[1]))
    for i, idx in enumerate(valid_indices):
        result[idx] = embeddings[i]

    return result


# For backward compatibility, keep aliases with the old function names
encode_with_faplm = encode_with_esm
batch_encode_with_faplm = batch_encode_with_esm


def load_esm_embedding(protein_name: str, data_dir: str) -> np.ndarray:
    """
    Load a preprocessed ESM embedding

    Args:
        protein_name: Protein name
        data_dir: Data directory

    Returns:
        np.ndarray: ESM embedding
    """
    import os
    import numpy as np

    # Build the embedding file path
    embedding_path = os.path.join(data_dir, protein_name, f"{protein_name}_esm_650M_embedding.npz")

    # Check whether the file exists
    if not os.path.exists(embedding_path):
        return None

    # Load the embedding
    try:
        data = np.load(embedding_path)
        embedding = data['embedding']
        return embedding
    except Exception as e:
        print(f"Error while loading the ESM embedding for protein {protein_name}: {str(e)}")
        return None


if __name__ == "__main__":
    # Test code
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    from src.config import PROTEIN_SEQUENCE_FILE

    # Configure logging
    logging.basicConfig(level=logging.INFO)

    # Load the sequence data
    sequences = load_protein_sequences(PROTEIN_SEQUENCE_FILE)
    print(f"Loaded {len(sequences)} protein sequences")

    # Test single-sequence encoding
    if sequences:
        gene_name = next(iter(sequences.keys()))
        sequence = sequences[gene_name]
        encoded, valid_len = encode_sequence(sequence)
        print(f"Gene: {gene_name}, sequence length: {valid_len}")
        print(f"First 20 elements of the encoded sequence: {encoded[:20]}")

        # Test ESM encoding
        try:
            print("\nTesting ESM encoding...")
            embedding = encode_with_esm(sequence)
            print(f"ESM embedding shape: {embedding.shape}")
        except Exception as e:
            print(f"ESM encoding test failed: {str(e)}")
