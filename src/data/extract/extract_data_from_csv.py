import pandas as pd
import argparse
import os

def extract_data_from_csv(file_path, columns=None, output_path=None):
    """
    Extracts data from a CSV file.

    Parameters:
    - file_path (str): The path to the CSV file.
    - columns (list, optional): List of columns to extract. If None, all columns are extracted.
    - output_path (str, optional): Path to save the extracted data.

    Returns:
    - pd.DataFrame: DataFrame containing the extracted data.
    """
    try:
        data = pd.read_csv(file_path, low_memory=False)
        extracted_data = extract_ban_order(data)

        if output_path:
            # Create output directory if it doesn't exist
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # Save DataFrame directly (extract_ban_order now returns DataFrame)
            extracted_data.to_csv(output_path, index=False)
            print(f"Data saved to: {output_path}")
        
        return extracted_data
    except Exception as e:
        print(f"An error occurred while extracting data: {e}")
        return None
    
def extract_ban_order(data):
    """
    Extracts the ban/pick order from the given DataFrame using blue/red team format.

    Parameters:
    - data (pd.DataFrame): DataFrame containing the data.

    Returns:
    - pd.DataFrame: DataFrame with filtered ban/pick data in draft order.
    """
    # Define columns in proper draft order
    draft_columns = [
        "patch", "teamname", "blue_won",
        # First ban phase
        "blue_ban1", "red_ban1", "blue_ban2", "red_ban2", "blue_ban3", "red_ban3",
        # First pick phase  
        "blue_pick1", "red_pick1", "red_pick2", "blue_pick2", "blue_pick3", "red_pick3",
        # Second ban phase
        "blue_ban4", "red_ban4", "red_ban5", "blue_ban5",
        # Second pick phase
        "red_pick4", "blue_pick4", "blue_pick5", "red_pick5",
        # Role assignments
        "blue_top", "blue_jungle", "blue_mid", "blue_adc", "blue_support",
        "red_top", "red_jungle", "red_mid", "red_adc", "red_support"
    ]
    
    try:
        # Check which columns exist in the data
        available_columns = [col for col in draft_columns if col in data.columns]
        missing_columns = [col for col in draft_columns if col not in data.columns]
        
        if missing_columns:
            print(f"⚠️  Missing columns: {missing_columns}")
        
        if len(available_columns) < 3:  # At least patch, teamname, and one other column
            print("❌ Insufficient columns available for extraction")
            return pd.DataFrame()
        
        # Extract available columns
        filtered_data = data[available_columns].copy()
        
        # Remove rows where all ban/pick columns are NaN
        ban_pick_cols = [col for col in available_columns if col not in ['patch', 'teamname']]
        filtered_data = filtered_data.dropna(subset=ban_pick_cols, how='all')
        
        print(f"📊 Original rows: {len(data)}")
        print(f"📊 Filtered rows: {len(filtered_data)}")
        print(f"📊 Removed rows: {len(data) - len(filtered_data)}")
        print(f"📋 Available columns: {len(available_columns)}")
        
        return filtered_data
    except KeyError as e:
        print(f"❌ Column error: {e}")
        print(f"Available columns in data: {list(data.columns)}")
        return pd.DataFrame()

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


def parse_arguments():
    """
    Parse command line arguments.
    
    Returns:
    - argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Extract ban/pick data from LoL esports CSV file and split by patch",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Create patch-specific CSV files
  python extract_data_from_csv.py -i data/raw/match_data.csv -o data/processed/ --split-patches
  
  # Create single combined file
  python extract_data_from_csv.py -i data/raw/match_data.csv -o data/processed/combined.csv
  
  # With verbose output
  python extract_data_from_csv.py -i data/raw/match_data.csv -o data/processed/ --split-patches --verbose
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='Path to the input CSV file'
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
    
    return parser.parse_args()

def main():
    """
    Main function to run the extraction with command line arguments.
    """
    args = parse_arguments()
    
    # Validate input file exists
    if not os.path.exists(args.input):
        print(f"❌ Error: Input file '{args.input}' does not exist")
        return
    
    if args.verbose:
        print(f"📁 Input file: {args.input}")
        print(f"📁 Output: {args.output}")
        print(f"🔀 Split by patches: {args.split_patches}")
    
    # Extract data
    print("🔄 Starting data extraction...")
    
    try:
        data = pd.read_csv(args.input, low_memory=False)
        
        extracted_data = extract_ban_order(data)
        
        if extracted_data is not None and len(extracted_data) > 0:
            print(f"✅ Successfully extracted {len(extracted_data)} rows")
            
            if args.split_patches:
                # Split by patches and create separate files
                if os.path.isfile(args.output):
                    # If output is a file, use its directory
                    output_dir = os.path.dirname(args.output)
                else:
                    # If output is a directory, use it directly
                    output_dir = args.output
                
                patch_files = create_patch_csvs(extracted_data, output_dir)
                
                print(f"\n📋 Summary:")
                print(f"💾 Created {len(patch_files)} patch-specific CSV files in: {output_dir}")
                
                if args.verbose:
                    print("\n📄 Files created:")
                    for patch, filepath in patch_files.items():
                        file_size = os.path.getsize(filepath)
                        print(f"  - {os.path.basename(filepath)} ({file_size:,} bytes)")
                
            else:
                # Create single combined file
                output_path = args.output
                if os.path.isdir(args.output):
                    # If output is a directory, create filename
                    input_filename = os.path.basename(args.input)
                    name, ext = os.path.splitext(input_filename)
                    output_path = os.path.join(args.output, f"{name}_extracted{ext}")
                
                # Create output directory if it doesn't exist
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                
                # Save combined data
                extracted_data.to_csv(output_path, index=False)
                print(f"💾 Data saved to: {output_path}")
            
            if args.verbose:
                print("\n📋 First 5 rows of extracted data:")
                print(extracted_data.head())
                
                print("\n📊 Patch distribution:")
                patch_counts = extracted_data['patch'].value_counts().sort_index()
                for patch, count in patch_counts.items():
                    print(f"  - Patch {patch}: {count} rows")
                    
        else:
            print("❌ No data was extracted")
            
    except Exception as e:
        print(f"❌ Error during extraction: {e}")

if __name__ == "__main__":
    main()