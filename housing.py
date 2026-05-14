import csv

def delete_last_column(input_file, output_file):
    with open(input_file, 'r', newline='', encoding='utf-8') as infile:
        reader = csv.reader(infile)
        rows = [row[:-1] for row in reader]  # remove last column from each row

    with open(output_file, 'w', newline='', encoding='utf-8') as outfile:
        writer = csv.writer(outfile)
        writer.writerows(rows)

    print(f"Last column deleted successfully. Saved as '{output_file}'.")

# Example usage
input_path = "data/housing.csv"     # <-- replace with your CSV file name
output_path = "data/housing2.csv"   # <-- output file name

delete_last_column(input_path, output_path)
