import subprocess,os,glob,json,time,threading,tarfile
os.makedirs('/tmp/out',exist_ok=True); W='/tmp/out/'; T0=time.time()
def sh(c,t=5400,env=None):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,env={**os.environ,**(env or {})}); print(round(time.time()-T0),'$',c[:110],'rc',r.returncode,'\n',(r.stdout[-700:]+r.stderr[-1500:]) if r.returncode else r.stdout[-300:],flush=True); return r.returncode
import sys,io; from cryptography.fernet import Fernet
TAG=sys.argv[1]; assert TAG.replace('_','').isalnum(); FK=Fernet(os.environ.pop('BOX_KEY').encode())
def gh(*a): return subprocess.run(['gh','release',*a],capture_output=True,text=True)
r=gh('download','box','-p',f'{TAG}.box','-D','/tmp'); assert r.returncode==0,r.stderr[-300:]
open('/tmp/b.bin','wb').write(FK.decrypt(open(f'/tmp/{TAG}.box','rb').read())); os.makedirs('/tmp/a',exist_ok=True); os.makedirs('/tmp/w',exist_ok=True); tarfile.open('/tmp/b.bin').extractall('/tmp',filter='data'); PART=int(sys.argv[2]); S=sorted(glob.glob('/tmp/a/*.mp3'))[PART::5]
for f in S: subprocess.run(['ffmpeg','-v','error','-y','-i',f,'-ac','1','-ar','16000','/tmp/w/'+os.path.basename(f)[:-4]+'.wav'],check=True)
print('clips',len(S),flush=True); sh('pip install -q uv; nproc; df -h / | tail -1')
HEAD='''import glob,json,os,time,sys
F=sorted(glob.glob('/tmp/w/*.wav')); LG=lambda f:os.path.basename(f).split('_')[0]; W='/tmp/out/'
def save(name,R,load,t): json.dump(dict(engine=name,load=load,seconds=t,text=R),open(W+name+'.json','w'),ensure_ascii=False); print('clips',len(R),'load',round(load),'run',round(t),flush=True)
'''
open('/tmp/run_nemo.py','w').write(HEAD+'''
import torch,nemo.collections.asr as A
t=time.time(); m=A.models.ASRModel.restore_from('/tmp/multi.nemo',map_location='cuda' if torch.cuda.is_available() else 'cpu'); m.eval(); m.freeze(); L=time.time()-t
def txt(o):
    while isinstance(o,(list,tuple)): o=o[0] if o else ''
    return o if isinstance(o,str) else getattr(o,'text',str(o))
for dec in ('ctc','rnnt'):
    try:
        m.cur_decoder=dec; R={}; t=time.time()
        for f in F: R[os.path.basename(f)[:-4]]=txt(m.transcribe([f],batch_size=1,language_id=LG(f)))
        save('indic_'+dec,R,L,time.time()-t)
    except Exception as e: import traceback; traceback.print_exc()
''')
def nemo():
    sh('wget -q -O /tmp/multi.nemo https://objectstore.e2enetworks.net/indicconformer/models/indicconformer_stt_multi_hybrid_rnnt_600m.nemo; ls -la /tmp/multi.nemo')
    sh('sudo apt-get install -y -q libsndfile1 sox > /dev/null 2>&1; uv venv -q --python 3.10 /tmp/vn && uv pip install -q --python /tmp/vn/bin/python "setuptools<70" wheel Cython packaging "numpy<2" torch==2.4.1 torchaudio==2.4.1 && uv pip install -q --python /tmp/vn/bin/python --no-build-isolation-package youtokentome "nemo_toolkit[asr] @ git+https://github.com/AI4Bharat/NeMo.git@nemo-v2" "huggingface_hub<0.24" "transformers<4.45" "pytorch-lightning==2.4.0" "lightning==2.4.0" "torchmetrics<1.5" "pyarrow<19" "datasets<3"')
    sh('/tmp/vn/bin/python -c "import nemo.collections.asr" 2>&1 | tail -3; /tmp/vn/bin/python -m pip --version; uv pip list --python /tmp/vn/bin/python 2>/dev/null | grep -iE "lightning|numpy|hydra|omega|nemo|torch"'); sh('/tmp/vn/bin/python /tmp/run_nemo.py',env={'CUDA_VISIBLE_DEVICES':'1' if os.path.exists('/dev/nvidia1') else '0'})
def safe(f):
    try: f()
    except Exception as e: print(f.__name__,type(e).__name__,str(e)[:300],flush=True)
SAVED=set()
def up(f):
    for i in range(6):
        n='/tmp/'+TAG+'_'+os.path.basename(f)[:-5]+f'_{PART}.box'; open(n,'wb').write(FK.encrypt(open(f,'rb').read())); r=gh('upload','box',n,'--clobber')
        if r.returncode==0: SAVED.add(f); print('saved',flush=True); return
        print('upload retry',flush=True); time.sleep(10*(i+1))
def watch():
    while True:
        time.sleep(20)
        for f in glob.glob(W+'*.json'):
            if f not in SAVED and time.time()-os.path.getmtime(f)>15: up(f)
threading.Thread(target=watch,daemon=True).start(); safe(nemo); t9=time.time()
while len(SAVED)<len(glob.glob(W+'*.json')) and time.time()-t9<600: time.sleep(5)
print('ALL END',round(time.time()-T0)); sys.stdout.flush(); os._exit(0 if len(SAVED)==2 else 1)
