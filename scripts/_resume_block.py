import sys,re
p='REPORT_FOR_AARYAMAN.md'; s=open(p).read()
new=open(sys.argv[1]).read().rstrip('\n')
a=s.index('## RESUME HERE'); b=s.index('<!-- END RESUME -->')
open(p,'w').write(s[:a]+new+'\n'+s[b:])
