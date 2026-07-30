import io
p='run_batch.py'
s=open(p,encoding='utf-8').read()
start=s.find('        # Persist FULL stdout/stderr per command.')
end=s.find('        dt = time.time() - st')
assert start>0 and end>start, 'block not found'
block = (
'        # Persist FULL stdout/stderr per command. Printing only filtered\n'
'        # lines loses the output of any script that reports to stdout and\n'
'        # nowhere else — ip_feature_test.py ran successfully in the H.2 batch\n'
'        # and its results were unrecoverable, because unlike the training\n'
'        # scripts it does not write to run_logger.\n'
'        try:\n'
'            os.makedirs(OUT_DIR, exist_ok=True)\n'
'            with open(os.path.join(OUT_DIR, "%02d.log" % i), "w",\n'
'                      encoding="utf-8") as fh:\n'
'                fh.write("$ " + cmd + "\n\n")\n'
'                fh.write(p.stdout or "")\n'
'                fh.write("\n--- stderr ---\n")\n'
'                fh.write(p.stderr or "")\n'
'        except Exception as e:\n'
'            print("        [warn] could not save output: %s" % e, flush=True)\n'
)
open(p,'w',encoding='utf-8').write(s[:start]+block+s[end:])
print('run_batch.py repaired')
