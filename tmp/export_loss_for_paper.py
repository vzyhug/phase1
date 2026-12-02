import runpy
from pathlib import Path
result=runpy.run_path('tmp/validate_loss_mechanism.py')
figure=result['scope']['fig']
folder=Path('output/pdf/figures');folder.mkdir(parents=True,exist_ok=True)
for extension in ['pdf','png','svg']:
 figure.savefig(folder/f'loss_mechanism_3600.{extension}',dpi=600,facecolor='white',bbox_inches='tight')
print('Exported the simplified figure for the paper.')
