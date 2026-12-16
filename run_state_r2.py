import subprocess, sys
sys.exit(subprocess.call([sys.executable, "laosa.py", "--state_aware"] + sys.argv[1:]))
