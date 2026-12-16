import subprocess, sys
sys.exit(subprocess.call([sys.executable, "fab30.py"] + sys.argv[1:]))
