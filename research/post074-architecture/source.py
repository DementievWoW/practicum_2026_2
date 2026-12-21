"""Access only the local scorer, columns and arithmetic coordinate transform."""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'scripts/ner')]
import score
from cpu90_candidate import columns

CLASSES = score.load_classes(ROOT/'extracted/docs/classes.md')

def get_restore():
    path = ROOT/'scripts/ner/cpu90_orientation.py'
    func, = [f for f in ast.parse(path.read_text()).body
             if isinstance(f, ast.FunctionDef) and f.name == 'restore']
    assert all(isinstance(t.func, ast.Name) and t.func.id=='ValueError'
               for t in ast.walk(func) if isinstance(t, ast.Call))
    namespace = {'__builtins__': {'ValueError': ValueError}}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['restore']

restore = get_restore()
