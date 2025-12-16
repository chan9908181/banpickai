#!/usr/bin/env python3
"""
Champion One-Hot Encoding Script
Converts champion names in CSV files to one-hot vector representations.
"""

import pandas as pd
import numpy as np
import json
import os
import argparse
from pathlib import Path


class ChampionEncoder:
    """
    Class to handle champion name to one-hot vector encoding.
    """
    
    def __init__(self):
        self.champion_to_index = {}
        self.index_to_champion = {}
        self.num_champions = 0
        
    def fit(self, data):
        """
        Create champion mappings from the data.
        
        Parameters:
        - data (pd.DataFrame): DataFrame containing champion names
        """
        print("🔍 Analyzing champion names...")
        
        # Extract all unique champion names from blue/red format
        champion_columns = [
            # Ban columns
            'blue_ban1', 'red_ban1', 'blue_ban2', 'red_ban2', 'blue_ban3', 'red_ban3',
            'blue_ban4', 'red_ban4', 'red_ban5', 'blue_ban5',
            # Pick columns
            'blue_pick1', 'red_pick1', 'red_pick2', 'blue_pick2', 'blue_pick3', 'red_pick3',
            'red_pick4', 'blue_pick4', 'blue_pick5', 'red_pick5',
            # Role columns
            'blue_top', 'blue_jungle', 'blue_mid', 'blue_adc', 'blue_support',
            'red_top', 'red_jungle', 'red_mid', 'red_adc', 'red_support'
        ]
        
        all_champions = set()
        
        for col in champion_columns:
            if col in data.columns:
                unique_champs = data[col].dropna().unique()
                # Filter out empty strings and NaN
                valid_champs = [str(champ).strip() for champ in unique_champs 
                               if str(champ).strip() != '' and str(champ).lower() != 'nan']
                all_champions.update(valid_champs)
        
        # Remove invalid entries
        all_champions = {champ for champ in all_champions 
                        if champ and champ.lower() not in ['nan', 'none', 'null', '']}
        
        # Sort for consistent ordering
        sorted_champions = sorted(all_champions)
        
        # Create mappings
        self.champion_to_index = {champion: idx for idx, champion in enumerate(sorted_champions)}
        self.index_to_champion = {idx: champion for idx, champion in enumerate(sorted_champions)}
        self.num_champions = len(sorted_champions)
        
        print(f"📊 Found {self.num_champions} unique champions")
        print(f"🎯 First 10: {sorted_champions[:10]}")
        
        return self
    
    def encode_champion(self, champion_name):
        """
        Convert a single champion name to one-hot vector.
        
        Parameters:
        - champion_name (str): Name of the champion
        
        Returns:
        - list: One-hot encoded vector
        """
        vector = [0] * self.num_champions
        
        if champion_name and str(champion_name).strip() != '' and champion_name in self.champion_to_index:
            vector[self.champion_to_index[champion_name]] = 1
        
        return vector
    
    def encode_sequence(self, row, sequence_type='draft_order'):
        """
        Encode draft sequence or team role assignments to one-hot vectors.
        
        Parameters:
        - row (pd.Series): Row containing champion data
        - sequence_type (str): 'draft_order', 'blue_team', or 'red_team'
        
        Returns:
        - np.ndarray: Matrix of one-hot vectors
        """
        if sequence_type == 'draft_order':
            # Full draft order as it happens in game
            columns = [
                'blue_ban1', 'red_ban1', 'blue_ban2', 'red_ban2', 'blue_ban3', 'red_ban3',
                'blue_pick1', 'red_pick1', 'red_pick2', 'blue_pick2', 'blue_pick3', 'red_pick3',
                'red_ban4', 'blue_ban4', 'red_ban5', 'blue_ban5',
                'red_pick4', 'blue_pick4', 'blue_pick5', 'red_pick5'
            ]
        elif sequence_type == 'blue_team':
            # Blue team's picks and roles (10 positions)
            columns = [
                'blue_pick1', 'blue_pick2', 'blue_pick3', 'blue_pick4', 'blue_pick5',
                'blue_top', 'blue_jungle', 'blue_mid', 'blue_adc', 'blue_support'
            ]
        elif sequence_type == 'red_team':
            # Red team's picks and roles (10 positions)
            columns = [
                'red_pick1', 'red_pick2', 'red_pick3', 'red_pick4', 'red_pick5',
                'red_top', 'red_jungle', 'red_mid', 'red_adc', 'red_support'
            ]
        else:
            raise ValueError("sequence_type must be 'draft_order', 'blue_team', or 'red_team'")
        
        encoded_matrix = []
        for col in columns:
            champion = row[col] if col in row else ''
            one_hot = self.encode_champion(champion)
            encoded_matrix.append(one_hot)
        
        return np.array(encoded_matrix)
    
    def save_mappings(self, filepath):
        """
        Save champion mappings to JSON file.
        
        Parameters:
        - filepath (str): Path to save the mappings
        """
        mappings = {
            'champion_to_index': self.champion_to_index,
            'index_to_champion': self.index_to_champion,
            'num_champions': self.num_champions,
            'vector_size': self.num_champions
        }
        
        with open(filepath, 'w') as f:
            json.dump(mappings, f, indent=2)
        
        print(f"💾 Champion mappings saved to: {filepath}")


def process_single_csv(csv_path, encoder, output_dir):
    """
    Process a single CSV file and create encoded versions.
    
    Parameters:
    - csv_path (str): Path to the input CSV file
    - encoder (ChampionEncoder): Fitted encoder
    - output_dir (str): Directory to save encoded files
    
    Returns:
    - dict: Information about the processed file
    """
    print(f"📄 Processing: {os.path.basename(csv_path)}")
    
    # Load the CSV file
    df = pd.read_csv(csv_path)
    
    if len(df) == 0:
        print(f"⚠️  Empty file: {csv_path}")
        return None
    
    # Create output filename
    filename = os.path.splitext(os.path.basename(csv_path))[0]
    
    # Encode ban/pick sequences
    ban_pick_encoded = []
    role_encoded = []
    metadata = []
    
    for idx, row in df.iterrows():
        # Encode full draft sequence (20 positions: bans + picks in order)
        draft_matrix = encoder.encode_sequence(row, 'draft_order')
        ban_pick_encoded.append(draft_matrix)
        
        # Encode team compositions (picks + roles for both teams)
        blue_matrix = encoder.encode_sequence(row, 'blue_team')  # 10 positions (5 picks + 5 roles)
        red_matrix = encoder.encode_sequence(row, 'red_team')    # 10 positions (5 picks + 5 roles)
        
        # Combine: blue team (10) + red team (10) = 20 positions total
        # Game result will be stored in metadata for use as labels
        team_matrix = np.vstack([blue_matrix, red_matrix])
        role_encoded.append(team_matrix)
        
        # Save metadata
        metadata.append({
            'patch': row['patch'],
            'teamname': row['teamname'],
            'blue_won': row['blue_won'] if 'blue_won' in row else None,
            'original_row': idx
        })
    
    # Convert to numpy arrays
    ban_pick_array = np.array(ban_pick_encoded)
    role_array = np.array(role_encoded)
    
    # Save encoded arrays
    draft_file = os.path.join(output_dir, f"{filename}_draft_order_onehot.npy")
    teams_file = os.path.join(output_dir, f"{filename}_team_compositions_onehot.npy")
    meta_file = os.path.join(output_dir, f"{filename}_metadata.json")
    
    np.save(draft_file, ban_pick_array)
    np.save(teams_file, role_array)
    
    with open(meta_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Create summary CSV with encoded data
    summary_data = []
    for idx, row in df.iterrows():
        # Create a flattened representation for CSV
        summary_row = {
            'patch': row['patch'],
            'teamname': row['teamname'],
            'blue_won': row['blue_won'] if 'blue_won' in row else None
        }
        
        # Add all blue/red columns with their original names and indices
        blue_red_columns = [
            'blue_ban1', 'red_ban1', 'blue_ban2', 'red_ban2', 'blue_ban3', 'red_ban3',
            'blue_pick1', 'red_pick1', 'red_pick2', 'blue_pick2', 'blue_pick3', 'red_pick3',
            'red_ban4', 'blue_ban4', 'red_ban5', 'blue_ban5',
            'red_pick4', 'blue_pick4', 'blue_pick5', 'red_pick5',
            'blue_top', 'blue_jungle', 'blue_mid', 'blue_adc', 'blue_support',
            'red_top', 'red_jungle', 'red_mid', 'red_adc', 'red_support'
        ]
        
        for col in blue_red_columns:
            if col in row:
                champion_name = row[col]
                summary_row[col] = champion_name
                summary_row[f'{col}_idx'] = encoder.champion_to_index.get(champion_name, -1)
        summary_data.append(summary_row)
    
    summary_df = pd.DataFrame(summary_data)
    summary_file = os.path.join(output_dir, f"{filename}_with_indices.csv")
    summary_df.to_csv(summary_file, index=False)
    
    file_info = {
        'original_file': csv_path,
        'rows_processed': len(df),
        'draft_order_shape': ban_pick_array.shape,
        'team_compositions_shape': role_array.shape,
        'files_created': {
            'draft_order_onehot': draft_file,
            'team_compositions_onehot': teams_file,
            'metadata': meta_file,
            'summary_with_indices': summary_file
        }
    }
    
    print(f"  ✅ Processed {len(df)} rows")
    print(f"  📊 Draft order shape: {ban_pick_array.shape}")
    print(f"  📊 Team compositions shape: {role_array.shape}")
    
    return file_info


def process_patch_directory(input_dir, output_dir):
    """
    Process all CSV files in a directory (patch files).
    
    Parameters:
    - input_dir (str): Directory containing patch CSV files
    - output_dir (str): Directory to save encoded files
    """
    print(f"🔄 Processing patch directory: {input_dir}")
    
    # Find all CSV files
    csv_files = list(Path(input_dir).glob("*.csv"))
    
    if not csv_files:
        print(f"❌ No CSV files found in {input_dir}")
        return
    
    print(f"📁 Found {len(csv_files)} CSV files")
    
    # Load all data to fit the encoder
    all_data = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            all_data.append(df)
        except Exception as e:
            print(f"⚠️  Error loading {csv_file}: {e}")
    
    if not all_data:
        print("❌ No valid CSV files could be loaded")
        return
    
    # Combine all data for fitting encoder
    combined_data = pd.concat(all_data, ignore_index=True)
    
    # Create and fit encoder
    encoder = ChampionEncoder()
    encoder.fit(combined_data)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save champion mappings
    encoder.save_mappings(os.path.join(output_dir, 'champion_mappings.json'))
    
    # Process each CSV file
    results = []
    for csv_file in csv_files:
        try:
            result = process_single_csv(str(csv_file), encoder, output_dir)
            if result:
                results.append(result)
        except Exception as e:
            print(f"❌ Error processing {csv_file}: {e}")
    
    # Save processing summary
    summary = {
        'total_files_processed': len(results),
        'total_champions': encoder.num_champions,
        'vector_size': encoder.num_champions,
        'files': results,
        'data_description': {
            'draft_order_onehot': 'Shape: (sequences, 20_positions, num_champions) - Full draft order: blue_ban1, red_ban1, ..., red_pick5',
            'team_compositions_onehot': 'Shape: (sequences, 20_positions, num_champions) - Team comps: blue (5 picks + 5 roles) + red (5 picks + 5 roles)',
            'metadata': 'Patch, team information, and game results for each sequence',
            'champion_mappings': 'Champion name to index mappings',
            'summary_with_indices': 'Original blue/red data with champion indices added',
            'team_comp_structure': 'Positions 0-9: Blue team (5 picks + 5 roles), Positions 10-19: Red team (5 picks + 5 roles). Game result stored in metadata as blue_won for use as labels.'
        }
    }
    
    with open(os.path.join(output_dir, 'encoding_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📋 Processing Summary:")
    print(f"📄 Files processed: {len(results)}")
    print(f"🎯 Total champions: {encoder.num_champions}")
    print(f"💾 Output directory: {output_dir}")
    print(f"📊 Encoding summary saved to: encoding_summary.json")


def main():
    """
    Main function with command line interface.
    """
    parser = argparse.ArgumentParser(
        description="Convert champion names to one-hot vectors",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all patch CSV files in a directory
  python champion_onehot_encoder.py -i data/processed/2025 -o data/encoded/2025
  
  # Process a single CSV file
  python champion_onehot_encoder.py -i data/processed/2025/patch_15_01.csv -o data/encoded/patch_15_01
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='Input CSV file or directory containing CSV files'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        required=True,
        help='Output directory for encoded files'
    )
    
    args = parser.parse_args()
    
    # Check if input is file or directory
    if os.path.isfile(args.input):
        print("🔄 Processing single CSV file...")
        
        # Load and fit encoder on single file
        df = pd.read_csv(args.input)
        encoder = ChampionEncoder()
        encoder.fit(df)
        
        # Create output directory
        os.makedirs(args.output, exist_ok=True)
        
        # Save mappings
        encoder.save_mappings(os.path.join(args.output, 'champion_mappings.json'))
        
        # Process the file
        result = process_single_csv(args.input, encoder, args.output)
        
        if result:
            print(f"\n✅ Successfully processed: {os.path.basename(args.input)}")
        else:
            print(f"\n❌ Failed to process: {os.path.basename(args.input)}")
            
    elif os.path.isdir(args.input):
        print("🔄 Processing directory of CSV files...")
        process_patch_directory(args.input, args.output)
        
    else:
        print(f"❌ Input path does not exist: {args.input}")


if __name__ == "__main__":
    main()