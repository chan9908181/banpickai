#!/usr/bin/env python3
"""
Data Transformation Script
Converts traditional LoL esports data format to blue/red team draft order format.
"""

import pandas as pd
import numpy as np
import argparse
import os
from pathlib import Path


def extract_ban_order_with_roles(data):
    """
    Extract ban/pick sequences and role assignments from LoL esports data.
    
    The original script that worked, but now converts to blue/red format.
    
    Parameters:
    - data (pd.DataFrame): Raw esports data
    
    Returns:
    - pd.DataFrame: Converted data in blue/red format
    """
    print("🔄 Processing raw esports data...")
    
    # Get team summary rows (participantid 100 and 200)
    team_rows = data[data['participantid'].isin([100, 200])].copy()
    
    if len(team_rows) == 0:
        print("❌ No team summary rows found (participantid 100/200)")
        return pd.DataFrame()
    
    # Get player rows (participantid 1-10) for role mapping
    player_rows = data[data['participantid'].isin(range(1, 11))].copy()
    
    print(f"📊 Found {len(team_rows)} team rows and {len(player_rows)} player rows")
    
    # Group by game
    game_groups = team_rows.groupby('gameid')
    
    results = []
    
    for game_id, game_data in game_groups:
        try:
            # Should have exactly 2 rows per game (blue and red team)
            if len(game_data) != 2:
                print(f"⚠️  Skipping game {game_id}: expected 2 team rows, got {len(game_data)}")
                continue
            
            # Get blue and red team data
            blue_team = game_data[game_data['participantid'] == 100].iloc[0]
            red_team = game_data[game_data['participantid'] == 200].iloc[0]
            
            # Get player data for this game
            game_players = player_rows[player_rows['gameid'] == game_id]
            
            if len(game_players) != 10:
                print(f"⚠️  Skipping game {game_id}: expected 10 players, got {len(game_players)}")
                continue
            
            # Create role mappings
            blue_players = game_players[game_players['participantid'].isin([1, 2, 3, 4, 5])]
            red_players = game_players[game_players['participantid'].isin([6, 7, 8, 9, 10])]
            
            # Map positions to roles (assuming standard order)
            position_map = {
                'top': 1, 'jng': 2, 'mid': 3, 'bot': 4, 'sup': 5
            }
            
            # Create role assignments
            blue_roles = {}
            red_roles = {}
            
            for _, player in blue_players.iterrows():
                pos = player['position']
                champion = player['champion']
                
                if pos == 'top':
                    blue_roles['blue_top'] = champion
                elif pos == 'jng':
                    blue_roles['blue_jungle'] = champion
                elif pos == 'mid':
                    blue_roles['blue_mid'] = champion
                elif pos == 'bot':
                    blue_roles['blue_adc'] = champion
                elif pos == 'sup':
                    blue_roles['blue_support'] = champion
            
            for _, player in red_players.iterrows():
                pos = player['position']
                champion = player['champion']
                
                if pos == 'top':
                    red_roles['red_top'] = champion
                elif pos == 'jng':
                    red_roles['red_jungle'] = champion
                elif pos == 'mid':
                    red_roles['red_mid'] = champion
                elif pos == 'bot':
                    red_roles['red_adc'] = champion
                elif pos == 'sup':
                    red_roles['red_support'] = champion
            
            # Create game row with blue/red draft order
            game_row = {
                'patch': blue_team['patch'],
                'teamname': f"{blue_team['teamname']}_vs_{red_team['teamname']}",
                'blue_won': 1 if blue_team['result'] == 1 else 0,
                
                # Draft order: First ban phase (alternating)
                'blue_ban1': blue_team['ban1'],
                'red_ban1': red_team['ban1'],
                'blue_ban2': blue_team['ban2'],
                'red_ban2': red_team['ban2'],
                'blue_ban3': blue_team['ban3'],
                'red_ban3': red_team['ban3'],
                
                # First pick phase (red picks first, then alternating)
                'blue_pick1': blue_team['pick1'],
                'red_pick1': red_team['pick1'],
                'red_pick2': red_team['pick2'],
                'blue_pick2': blue_team['pick2'],
                'blue_pick3': blue_team['pick3'],
                'red_pick3': red_team['pick3'],
                
                # Second ban phase (red starts)
                'red_ban4': red_team['ban4'],
                'blue_ban4': blue_team['ban4'],
                'red_ban5': red_team['ban5'],
                'blue_ban5': blue_team['ban5'],
                
                # Second pick phase (red picks first)
                'red_pick4': red_team['pick4'],
                'blue_pick4': blue_team['pick4'],
                'blue_pick5': blue_team['pick5'],
                'red_pick5': red_team['pick5'],
            }
            
            # Add role assignments
            game_row.update(blue_roles)
            game_row.update(red_roles)
            
            results.append(game_row)
            
        except Exception as e:
            print(f"⚠️  Error processing game {game_id}: {e}")
            continue
    
    if not results:
        print("❌ No valid games processed")
        return pd.DataFrame()
    
    # Convert to DataFrame
    result_df = pd.DataFrame(results)
    
    print(f"✅ Successfully processed {len(result_df)} games")
    print(f"📊 Columns: {list(result_df.columns)}")
    
    return result_df


def create_patch_csvs(data, output_dir):
    """
    Create separate CSV files for each patch.
    
    Parameters:
    - data (pd.DataFrame): DataFrame containing the extracted data
    - output_dir (str): Directory to save patch-specific CSV files
    
    Returns:
    - dict: Dictionary with patch names as keys and file paths as values
    """
    patch_files = {}
    
    # Get unique patches
    unique_patches = data['patch'].unique()
    print(f"📊 Found {len(unique_patches)} unique patches: {sorted(unique_patches)}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    for patch in unique_patches:
        # Filter data for this patch
        patch_data = data[data['patch'] == patch]
        
        # Create safe filename (replace dots and spaces)
        safe_patch_name = str(patch).replace('.', '_').replace(' ', '_')
        filename = f"patch_{safe_patch_name}.csv"
        filepath = os.path.join(output_dir, filename)
        
        # Save patch data
        patch_data.to_csv(filepath, index=False)
        patch_files[patch] = filepath
        
        print(f"✅ Patch {patch}: {len(patch_data)} rows saved to {filename}")
    
    return patch_files


def main():
    """
    Main function with command line interface.
    """
    parser = argparse.ArgumentParser(
        description="Transform raw LoL esports data to blue/red draft order format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Transform raw data and create patch-specific files
  python transform_to_blue_red.py -i data/raw/match_data.csv -o data/processed/2025 --split-patches
  
  # Create single combined file
  python transform_to_blue_red.py -i data/raw/match_data.csv -o data/processed/combined_blue_red.csv
  
  # With verbose output
  python transform_to_blue_red.py -i data/raw/match_data.csv -o data/processed/2025 --split-patches --verbose
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='Path to the input CSV file (raw LoL esports data)'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        required=True,
        help='Path to the output CSV file or directory'
    )
    
    parser.add_argument(
        '--split-patches',
        action='store_true',
        help='Create separate CSV files for each patch'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    args = parser.parse_args()
    
    # Validate input file exists
    if not os.path.exists(args.input):
        print(f"❌ Error: Input file '{args.input}' does not exist")
        return
    
    if args.verbose:
        print(f"📁 Input file: {args.input}")
        print(f"📁 Output: {args.output}")
        print(f"🔀 Split by patches: {args.split_patches}")
    
    # Transform data
    print("🔄 Starting data transformation...")
    
    try:
        # Load raw data
        print("📖 Loading raw data...")
        data = pd.read_csv(args.input, low_memory=False)
        print(f"📊 Loaded {len(data)} rows")
        
        # Transform to blue/red format
        transformed_data = extract_ban_order_with_roles(data)
        
        if transformed_data is not None and len(transformed_data) > 0:
            print(f"✅ Successfully transformed {len(transformed_data)} games")
            
            if args.split_patches:
                # Split by patches and create separate files
                if os.path.isfile(args.output):
                    # If output is a file, use its directory
                    output_dir = os.path.dirname(args.output)
                else:
                    # If output is a directory, use it directly
                    output_dir = args.output
                
                patch_files = create_patch_csvs(transformed_data, output_dir)
                
                print(f"\n📋 Summary:")
                print(f"💾 Created {len(patch_files)} patch-specific CSV files in: {output_dir}")
                
                if args.verbose:
                    print("\n📄 Files created:")
                    for patch, filepath in patch_files.items():
                        file_size = os.path.getsize(filepath)
                        rows = len(transformed_data[transformed_data['patch'] == patch])
                        print(f"  - {os.path.basename(filepath)} ({rows} games, {file_size:,} bytes)")
                
            else:
                # Create single combined file
                output_path = args.output
                if os.path.isdir(args.output):
                    # If output is a directory, create filename
                    input_filename = os.path.basename(args.input)
                    name, ext = os.path.splitext(input_filename)
                    output_path = os.path.join(args.output, f"{name}_blue_red{ext}")
                
                # Create output directory if it doesn't exist
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                
                # Save combined data
                transformed_data.to_csv(output_path, index=False)
                print(f"💾 Data saved to: {output_path}")
            
            if args.verbose:
                print("\n📋 First 3 rows of transformed data:")
                pd.set_option('display.max_columns', None)
                pd.set_option('display.width', None)
                print(transformed_data.head(3))
                
                print("\n📊 Patch distribution:")
                patch_counts = transformed_data['patch'].value_counts().sort_index()
                for patch, count in patch_counts.items():
                    print(f"  - Patch {patch}: {count} games")
                    
        else:
            print("❌ No data was transformed")
            
    except Exception as e:
        print(f"❌ Error during transformation: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()