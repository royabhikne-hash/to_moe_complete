import sys
import io
import runpy

# Run main.py as a script with two commands: 'config' then 'quit'.
sys.stdin = io.StringIO('config\\nquit\\n')
runpy.run_path('to_moe_final\\main.py', run_name='__main__')
