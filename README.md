python3 -c '
open("requirements.txt", "w").write("ifcopenshell>=0.8.0\nnumpy>=1.26.0\nscipy>=1.11.0\ntorch>=2.2.0\ntorch-geometric>=2.5.0\nplotly>=5.20.0\nstreamlit>=1.35.0\n")
open(".gitignore", "w").write("venv/\n__pycache__/\n*.pyc\n.DS_Store\n")
print("Done!")
'
