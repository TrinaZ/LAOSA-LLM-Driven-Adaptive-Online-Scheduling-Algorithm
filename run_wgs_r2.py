import subprocess, sys
sys.exit(subprocess.call([sys.executable, "laosa.py", "--mode", "main30"] + sys.argv[1:]))
