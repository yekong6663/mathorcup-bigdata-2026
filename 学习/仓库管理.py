"""Create/verify a private GitHub remote using the OS Git credential helper.
Never print or save credentials. No credentials are embedded in remote URLs.
"""
from pathlib import Path
import argparse,json,os,subprocess
import requests
R=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser();parser.add_argument('--create',action='store_true');args=parser.parse_args()
env=dict(os.environ,GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='never')
c=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',text=True,capture_output=True,timeout=30,env=env,cwd=R)
fields=dict(l.split('=',1) for l in c.stdout.splitlines() if '=' in l)
token=fields.get('password');assert token,'No GitHub credential available'
s=requests.Session();s.headers.update({'Authorization':'Bearer '+token,'Accept':'application/vnd.github+json','X-GitHub-Api-Version':'2022-11-28'})
u=s.get('https://api.github.com/user',timeout=30);u.raise_for_status();login=u.json()['login']
origin=subprocess.run(['git','remote','get-url','origin'],capture_output=True,text=True,cwd=R)
if origin.returncode==0:
 path=origin.stdout.strip().removeprefix('https://github.com/').removesuffix('.git')
 assert path.startswith(login+'/'),'Existing origin requires manual review'
 repo=s.get('https://api.github.com/repos/'+path,timeout=30);repo.raise_for_status();data=repo.json()
else:
 assert args.create,'No origin configured; pass --create'
 name='mathorcup-bigdata-2026'
 for candidate in [name,name+'-study',name+'-study-20261022']:
  exists=s.get(f'https://api.github.com/repos/{login}/{candidate}',timeout=30)
  if exists.status_code==404:name=candidate;break
 else:raise RuntimeError('All proposed repository names already exist')
 repo=s.post('https://api.github.com/user/repos',json={'name':name,'description':'MathorCup大数据竞赛备赛资料、优秀论文学习笔记与可复现学习计划','private':True,'auto_init':False},timeout=30)
 repo.raise_for_status();data=repo.json()
 assert data['private'] is True,'Private visibility verification failed'
 subprocess.run(['git','remote','add','origin',data['clone_url']],check=True,cwd=R)
assert data['private'] is True,'Remote exists but is not private; stopped without pushing'
verify=s.get(data['url'],timeout=30);verify.raise_for_status();data=verify.json();assert data['private'] is True
record={k:data[k] for k in ['full_name','html_url','clone_url','private','visibility']}
(R/'学习'/'00_来源与官方资料'/'仓库状态.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(record,ensure_ascii=False))
