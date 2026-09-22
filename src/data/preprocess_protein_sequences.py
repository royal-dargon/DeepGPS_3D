#!/usr/bin/env python
"""
Preprocess protein sequences with the ESM model and save the encoding results

This script reads protein sequences, encodes them with the ESM model, and saves
the results as NPZ files so that training can load them directly without
recomputing the ESM embeddings.
"""
import os
import sys
import argparse
import torch
import numpy as np
import logging
import time
from tqdm import tqdm

# Add the project root to the path
sys.path.append(os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))))

from src.data.sequence_utils import get_protein_sequence_for_gene
from src.config import PROCESSED_DATA_PATH, PROTEIN_SEQUENCE_FILE, MODEL_CONFIG, ESM_MODEL_SIZE, ESM_MODEL_CONFIGS

# Set up logging
def setup_logging(log_dir: str) -> logging.Logger:
    """Set up logging"""
    os.makedirs(log_dir, exist_ok=True)

    logger = logging.getLogger('preprocess')
    logger.setLevel(logging.INFO)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    log_path = os.path.join(log_dir, f'preprocess_{time.strftime("%Y%m%d_%H%M%S")}.log')
    file_handler = logging.FileHandler(log_path)
    file_handler.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger

def encode_with_esm(sequence: str, model, tokenizer, device: str):
    """Encode a protein sequence with the ESM model"""
    # If the sequence is empty, return a zero vector
    if not sequence:
        return np.zeros((MODEL_CONFIG['sequence_encoder']['esm_embed_dim'],), dtype=np.float32)

    # Process the sequence with the tokenizer
    inputs = tokenizer(sequence, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    # Compute the valid length
    valid_lens = attention_mask.sum(dim=1)

    # Encode the sequence with the model
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )

        # Get the hidden states
        if hasattr(outputs, 'last_hidden_state'):
            hidden_states = outputs.last_hidden_state
        else:
            hidden_states = outputs.hidden_states[-1]

        # Mean pooling
        mask = (torch.arange(hidden_states.shape[1], device=device)
                .unsqueeze(0).expand(hidden_states.shape[0], -1) < valid_lens.unsqueeze(1))
        mask = mask.unsqueeze(-1).float()

        # Sum over valid positions
        pooled = (hidden_states * mask).sum(dim=1)

        # Divide by the valid sequence length
        pooled = pooled / valid_lens.unsqueeze(1).float()

    return pooled[0].cpu().numpy()  # Return a numpy array

def process_proteins(data_path: str, esm_model_name: str, output_dir: str, device: str,
                     limit: int = None, log_dir: str = "logs", case_insensitive: bool = True):
    """Process all proteins and save the ESM embeddings"""
    logger = setup_logging(log_dir)

    # Set environment variables to disable Flash Attention and warnings
    os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
    os.environ["DISABLE_FLASH_ATTN_FOR_GEN"] = "1"

    logger.info(f"Using device: {device}")
    logger.info(f"Using ESM model: {esm_model_name}")
    logger.info(f"Ignore file extension case: {case_insensitive}")

    try:
        # Load the ESM model and tokenizer
        from transformers import AutoTokenizer, AutoModelForMaskedLM, AutoConfig

        logger.info("Loading the ESM model and tokenizer...")

        config_kwargs = {
            "attn_implementation": "eager"  # Explicitly use the standard attention implementation
        }

        config = AutoConfig.from_pretrained(esm_model_name, **config_kwargs, trust_remote_code=True)
        model = AutoModelForMaskedLM.from_pretrained(
            esm_model_name, config=config, trust_remote_code=True
        ).to(device).eval()  # Use float16 to save memory

        # Freeze the model parameters
        for param in model.parameters():
            param.requires_grad = False

        tokenizer = AutoTokenizer.from_pretrained(esm_model_name, trust_remote_code=True)

        # Get the list of proteins
        protein_list = [
            d for d in os.listdir(data_path)
            if os.path.isdir(os.path.join(data_path, d)) and
            os.path.exists(os.path.join(data_path, d, "nuc"))
        ]

        if limit:
            protein_list = protein_list[:limit]

        logger.info(f"Found {len(protein_list)} proteins to process")

        # Process each protein
        for i, protein_name in enumerate(tqdm(protein_list, desc="Processing proteins")):
            try:
                # Get the protein sequence
                sequence = get_protein_sequence_for_gene(protein_name, PROTEIN_SEQUENCE_FILE, case_insensitive=True)

                if sequence is None:
                    logger.warning(f"No sequence found for protein {protein_name}; skipping")
                    continue

                # Encode with the ESM model
                embedding = encode_with_esm(sequence, model, tokenizer, device)

                # Create the save directory
                protein_dir = os.path.join(output_dir, protein_name)
                os.makedirs(protein_dir, exist_ok=True)

                # Save the encoding result
                save_path = os.path.join(protein_dir, f"{protein_name}_esm_650M_embedding.npz")
                np.savez_compressed(save_path, embedding=embedding)

                if (i + 1) % 100 == 0:
                    logger.info(f"Processed {i + 1}/{len(protein_list)} proteins")

            except Exception as e:
                logger.error(f"Error while processing protein {protein_name}: {str(e)}")

        logger.info(f"Processing complete; processed {len(protein_list)} proteins in total")

    except Exception as e:
        logger.error(f"An error occurred: {str(e)}")
        raise

def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description='Preprocess protein sequences with the ESM model')
    parser.add_argument('--data-path', type=str, default=PROCESSED_DATA_PATH,
                        help='Path to the processed data')
    parser.add_argument('--output-dir', type=str, default=PROCESSED_DATA_PATH,
                        help='Output directory path')
    parser.add_argument('--esm-model', type=str, default=None,
                        help='ESM model name')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use')
    parser.add_argument('--limit', type=int, default=None,
                        help='Maximum number of proteins to process (for testing)')
    parser.add_argument('--log-dir', type=str, default='logs',
                        help='Log directory')
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    # If no ESM model is specified, use the model from the config file
    esm_model_name = args.esm_model
    if esm_model_name is None:
        esm_model_name = MODEL_CONFIG['sequence_encoder']['esm_model']

    process_proteins(
        args.data_path,
        esm_model_name,
        args.output_dir,
        args.device,
        args.limit,
        args.log_dir
    )
