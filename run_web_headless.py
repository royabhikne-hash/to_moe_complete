import sys
import io
import runpy

# Sequence:
# 1) web search <query>
# 2) confirm web call: y
# 3) confirm ingest: y
# 4) quit

cmds = 'web search python list comprehension examples\nY\nY\nquit\n'
sys.stdin = io.StringIO(cmds)
runpy.run_path('to_moe_final\\main.py', run_name='__main__')
