"""Check the actual notebook stress and residual definitions before executing it."""
from pathlib import Path
import ast
import json
import numpy as np
import torch

notebook = json.loads(Path('pinns-strain-sota-adaptive-2.ipynb').read_text())
namespace = {'torch':torch,'np':np}
for cell in notebook['cells']:
    if cell['cell_type'] != 'code':
        continue
    tree = ast.parse(''.join(cell['source']))
    definitions = [node for node in tree.body if isinstance(node,ast.FunctionDef)
                   and node.name in ['compute_stress_from_strain','_grad',
                                     'physics_residuals_collocation','sa_physics_residuals_pointwise']]
    if definitions:
        exec(compile(ast.Module(body=definitions,type_ignores=[]),'<notebook-functions>','exec'),namespace)

stress = namespace['compute_stress_from_strain'](0.,0.,.02,150.,.27)[2]
assert np.isclose(stress,150./(1+.27)*.02)

class QuadraticShear(torch.nn.Module):
    def forward(self,p):
        # Zero cubic terms retain the graph for exact zero second derivatives.
        zero = p[:,0]**3 * 0 + p[:,1]**3 * 0
        return torch.stack([zero,zero,(p[:,0]+p[:,1])**2,zero],1)

nu = .27
cfg = {'nu':nu}
torch.manual_seed(31)
pts = torch.rand(37,2)
expected_eq = 8*(1-nu)**2*(pts[:,0]+pts[:,1])**2
expected_co = torch.full((37,),16.)  # (-2 * d_xy (x+y)^2)^2 = 16
point_eq, point_co = namespace['sa_physics_residuals_pointwise'](QuadraticShear(),pts,cfg)
torch.testing.assert_close(point_eq,expected_eq)
torch.testing.assert_close(point_co,expected_co)
torch.manual_seed(31)
eq, co = namespace['physics_residuals_collocation'](QuadraticShear(),37,'cpu',cfg)
torch.testing.assert_close(eq,expected_eq.mean())
torch.testing.assert_close(co,expected_co.mean())
# Evaluate the actual data-loader assignment, not a copied angle implementation.
for cell in notebook['cells']:
    if cell['cell_type'] != 'code':continue
    for node in ast.parse(''.join(cell['source'])).body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='theta' for t in node.targets):
            local={'np':np,'e_xx':np.array([2.]),'e_yy':np.array([0.]),'e_xy':np.array([1.])}
            exec(compile(ast.Module(body=[node],type_ignores=[]),'<angle-assignment>','exec'),local)
            np.testing.assert_allclose(local['theta'],[np.pi/8])
print('Passed: actual notebook tensor stress, collocation/SA residuals, and principal orientation.')
