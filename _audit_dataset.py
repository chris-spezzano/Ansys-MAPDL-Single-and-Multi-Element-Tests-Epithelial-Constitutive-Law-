import sys; sys.path.insert(0, '.')
from extensions.pinn.dataset import build_dataset

df = build_dataset(
    'D:/New Downloads/a bunch of data (for chris)/a bunch of data (for chris)',
    conditions='all', stride=5, verbose=True,
)
print()
print('Columns:', list(df.columns))
print('Shape:', df.shape)
print()
print('Rows per condition:')
print(df.groupby(['condition_id', 'lambda_cc', 'prolif_rate']).size().to_string())
print()
print('Total unique conditions:', df['condition_id'].nunique())
