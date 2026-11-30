#!/usr/bin/env python3
"""Create RVmeas8_dump.pro: a copy of RVmeas8.pro whose final ``stop`` is replaced by a block that writes
``<outdir>/idl_dump.txt`` (best-fit parameters, errors, and per-pixel wave/flux/sigma/model).

The original file is not modified.  Usage:

    python tools/make_idl_dump.py /path/to/RVmeas8.pro [/path/to/RVmeas8_dump.pro]

Then in IDL (in the folder that contains DATA/), run RVmeas8_dump with the SAME keywords as usual but WITHOUT
/show, /ps, /pdf, /preview (they open interactive stops), e.g.

    IDL> RVmeas8_dump, /err, /xclude, /clean, /hjd, myobj="HD227680", /sb1, /xsmooth, key='DUMP'

and give the generated RES/<obj>_DUMP/idl_dump.txt to ``pyrv.legacy_idl.compare_dump``.
"""
import re
import sys

BLOCK = """\
; ---- pyrv dump (generated) ----
ymod_d=model(wave,bestpar)
openw,ulun,outdir+'idl_dump.txt',/get_lun
printf,ulun,'NSTAR',nstar,'NSPEC',nspec,'NLINE',nline,format='(A,1X,I5,1X,A,1X,I5,1X,A,1X,I5)'
for i=0,n_elements(bestpar)-1 do printf,ulun,'PAR',i,bestpar(i),perror(i),format='(A,I6,2E24.14)'
for il=0,nline-1 do printf,ulun,'LINE',il,line(il),lam0(il),format='(A,I5,1X,A,F14.5)'
for i=0,nspec-1 do for il=0,nline-1 do begin
   lst=where(wave(i,il,*) gt 0,count)
   for k=0,count-1 do printf,ulun,'DATA',i,il,wave(i,il,lst(k)),flux(i,il,lst(k)),sig(i,il,lst(k)),ymod_d(i,il,lst(k)),format='(A,2I5,4E24.14)'
endfor
printf,ulun,'BESTNORM',bestnorm,format='(A,E24.14)'
close,ulun
free_lun,ulun
print,'DUMP DONE: '+outdir+'idl_dump.txt'
; ---- end dump ----
"""


def main():
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else src.replace(".pro", "_dump.pro")
    lines = open(src).read().split("\n")
    # the final 'stop' of the main procedure: the last bare 'stop' before "print,'------------ DONE"
    done = max(i for i, l in enumerate(lines) if "DONE" in l and "print" in l)
    stop = max(i for i in range(done) if re.fullmatch(r"\s*stop\s*", lines[i]))
    lines[stop] = BLOCK
    text = "\n".join(lines)
    text = re.sub(r"(?im)^(\s*)pro\s+RVmeas8\b", r"\1PRO RVmeas8_dump", text, count=1)
    open(dst, "w").write(text)
    print("wrote", dst)


if __name__ == "__main__":
    main()
