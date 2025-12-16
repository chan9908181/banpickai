#!/usr/bin/env python3
"""
Progressive Sliding Window Sequence Preparation (Match-Level)
Creates sequences with increasing window sizes per match, keeping all sequences from the same match together.
"""

import numpy as np
import json
from pathlib import Path
import argparse
import os
from collections import defaultdict

def create_progressive_windows_by_match(draft_sequences, metadata, max_positions=20):
    """
    Create progressive windows grouped by match.

    Parameters:
    - draft_sequences (np.ndarray): Shape (num_sequences, 20, num_champions)
    - metadata (list of dict): Should contain 'match_id' per sequence, but will generate if missing
    - max_positions (int): Maximum number of positions

    Returns:
    - X_list: list of arrays for each window size
    - y_list: list of arrays for each window size
    - position_info: list of info per window
    - match_ids_window: list of match IDs for each sequence
    """
    print(f"🔄 Creating progressive sliding windows by match...")

    # Map match_id -> list of sequence indices
    match_to_indices = defaultdict(list)
    for idx, m in enumerate(metadata):
        match_id = m.get('match_id', f"match_{idx+1}")  # Use existing or generate
        match_to_indices[match_id].append(idx)

    X_list, y_list, position_info = [], [], []
    num_sequences, sequence_length, num_champions = draft_sequences.shape
    max_positions = min(max_positions, sequence_length)
    match_ids_window = []

    # For each progressive window
    for target_pos in range(1, max_positions):
        input_size = target_pos
        X_window = []
        y_window = []
        match_ids_current = []

        # Go match by match
        for match_id, seq_indices in match_to_indices.items():
            for seq_idx in seq_indices:
                X_window.append(draft_sequences[seq_idx, 0:target_pos, :])
                y_window.append(draft_sequences[seq_idx, target_pos, :])
                match_ids_current.append(match_id)

        X_window = np.array(X_window, dtype=np.float32)
        y_window = np.array(y_window, dtype=np.float32)
        match_ids_window.append(match_ids_current)

        # Info for this window
        position_names = [
            'blue_ban1','red_ban1','blue_ban2','red_ban2','blue_ban3','red_ban3',
            'blue_pick1','red_pick1','red_pick2','blue_pick2','blue_pick3','red_pick3',
            'red_ban4','blue_ban4','red_ban5','blue_ban5',
            'red_pick4','blue_pick4','blue_pick5','red_pick5'
        ]
        input_positions = position_names[0:target_pos]
        target_position = position_names[target_pos]

        info = {
            'window_id': target_pos,
            'input_size': input_size,
            'target_position_idx': target_pos,
            'input_positions': input_positions,
            'target_position': target_position,
            'X_shape': X_window.shape,
            'y_shape': y_window.shape,
            'samples': len(X_window)
        }

        X_list.append(X_window)
        y_list.append(y_window)
        position_info.append(info)

        print(f"  ✅ Window {target_pos}: X{X_window.shape}, y{y_window.shape}, matches={len(set(match_ids_current))}")

    return X_list, y_list, position_info, match_ids_window

def analyze_progressive_patterns(X_list, y_list, position_info, champion_mappings):
    """
    Analyze patterns in progressive windows.
    """
    print(f"\n📊 Analyzing progressive patterns...")
    index_to_champion = champion_mappings.get('index_to_champion', {})

    analysis = {
        'total_windows': len(X_list),
        'window_analysis': {},
        'champion_usage_by_position': {},
        'summary_stats': {}
    }

    for i, (X, y, info) in enumerate(zip(X_list, y_list, position_info)):
        window_id = info['window_id']
        target_position = info['target_position']
        champion_counts = {}
        valid_samples = 0

        for seq_idx in range(len(y)):
            target_vector = y[seq_idx]
            champion_idx = np.argmax(target_vector)
            if target_vector[champion_idx] > 0:
                valid_samples += 1
                champion_name = index_to_champion.get(str(champion_idx), f"Champion_{champion_idx}")
                champion_counts[champion_name] = champion_counts.get(champion_name, 0) + 1

        sorted_champions = sorted(champion_counts.items(), key=lambda x: x[1], reverse=True)
        window_analysis = {
            'target_position': target_position,
            'input_size': info['input_size'],
            'total_samples': len(y),
            'valid_samples': valid_samples,
            'unique_champions': len(champion_counts),
            'top_champions': sorted_champions[:10],
            'champion_diversity': len(champion_counts)/valid_samples if valid_samples>0 else 0
        }

        analysis['window_analysis'][window_id] = window_analysis
        analysis['champion_usage_by_position'][target_position] = sorted_champions[:5]

    total_samples = sum(info['samples'] for info in position_info)
    analysis['summary_stats'] = {
        'total_progressive_samples': total_samples,
        'positions_covered': [info['target_position'] for info in position_info],
        'window_sizes': [info['input_size'] for info in position_info]
    }

    return analysis

def save_progressive_windows(X_list, y_list, position_info, analysis, metadata, output_dir, match_ids_window):
    os.makedirs(output_dir, exist_ok=True)

    for i, (X, y, info, match_ids) in enumerate(zip(X_list, y_list, position_info, match_ids_window)):
        window_id = info['window_id']
        target_position = info['target_position']
        prefix = f"progressive_w{window_id:02d}_{target_position}_"

        np.save(os.path.join(output_dir, f"{prefix}X.npy"), X)
        np.save(os.path.join(output_dir, f"{prefix}y.npy"), y)
        with open(os.path.join(output_dir, f"{prefix}info.json"), 'w') as f:
            json.dump(info, f, indent=2)
        # Save match_ids for this window
        with open(os.path.join(output_dir, f"{prefix}match_ids.json"), 'w') as f:
            json.dump(match_ids, f, indent=2)

    with open(os.path.join(output_dir, 'progressive_analysis.json'), 'w') as f:
        json.dump(analysis, f, indent=2)
    with open(os.path.join(output_dir, 'original_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"\n💾 Progressive windows saved to {output_dir}")

def load_draft_order_data(encoded_dir):
    """
    Load draft order data from encoded directory.
    """
    print(f"📁 Loading draft order data from: {encoded_dir}")
    npy_files = list(Path(encoded_dir).glob("*_draft_order_onehot.npy"))
    if not npy_files:
        raise FileNotFoundError(f"No draft order .npy files found in {encoded_dir}")

    all_sequences = []
    all_metadata = []

    for npy_file in sorted(npy_files):
        sequences = np.load(npy_file)
        metadata_file = npy_file.parent / npy_file.name.replace('_draft_order_onehot.npy','_metadata.json')
        if metadata_file.exists():
            with open(metadata_file,'r') as f:
                metadata = json.load(f)
            all_sequences.append(sequences)
            all_metadata.extend(metadata)
        else:
            print(f"⚠️ Metadata file not found: {metadata_file}")

    combined_sequences = np.concatenate(all_sequences, axis=0)
    mappings_file = Path(encoded_dir)/'champion_mappings.json'
    champion_mappings = {}
    if mappings_file.exists():
        with open(mappings_file,'r') as f:
            champion_mappings = json.load(f)

    print(f"📊 Combined Data: Sequences={combined_sequences.shape[0]}, Positions={combined_sequences.shape[1]}, Champions={combined_sequences.shape[2]}")
    return combined_sequences, all_metadata, champion_mappings

def main():
    parser = argparse.ArgumentParser(
        description="Create progressive sliding windows grouped by match"
    )
    parser.add_argument('-i','--input', type=str, required=True, help='Directory containing draft order .npy files')
    parser.add_argument('-o','--output', type=str, help='Output directory for progressive window files')
    parser.add_argument('--max-positions', type=int, default=20)
    parser.add_argument('--analyze-only', action='store_true', help='Only analyze patterns, do not save files')

    args = parser.parse_args()

    draft_sequences, metadata, champion_mappings = load_draft_order_data(args.input)
    X_list, y_list, position_info, match_ids_window = create_progressive_windows_by_match(
        draft_sequences, metadata, args.max_positions
    )
    analysis = analyze_progressive_patterns(X_list, y_list, position_info, champion_mappings)

    if args.output and not args.analyze_only:
        save_progressive_windows(X_list, y_list, position_info, analysis, metadata, args.output, match_ids_window)
        print(f"\n✅ Progressive windows saved to: {args.output}")
    elif args.analyze_only:
        print("\n✅ Analysis complete!")

if __name__ == "__main__":
    main()