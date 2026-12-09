# AI_OWNED
"""Inside the evaluator image: real loader/client/scorer against a fake endpoint."""
import base64
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import tempfile
import threading
import subprocess
import os
from PIL import Image
from evalscope import TaskConfig,run_task
from evals.adapters.evalscope import config as adapter_config

requests=[]
class Endpoint(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        requests.append(body)
        response={'id':'fixture','object':'chat.completion','created':0,'model':body['model'],
                  'choices':[{'index':0,'message':{'role':'assistant','content':'ANSWER: A'},'finish_reason':'stop'}],
                  'usage':{'prompt_tokens':12,'completion_tokens':3,'total_tokens':15}}
        raw=json.dumps(response).encode()
        self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(raw)));self.end_headers();self.wfile.write(raw)

server=HTTPServer(('127.0.0.1',0),Endpoint)
thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
try:
    with tempfile.TemporaryDirectory() as temporary:
        root=Path(temporary);image=io.BytesIO();Image.new('RGB',(2,2),'red').save(image,format='PNG')
        data=root/'default_val.jsonl'
        video=root/'fixture.mp4'
        subprocess.run(['ffmpeg','-loglevel','error','-f','lavfi','-i','color=c=red:s=16x16:d=1','-r','1',str(video)],check=True)
        records=[{'question':'<image 1> What color is the square?','options':['Red','Blue'],
            'image_1':'data:image/png;base64,'+base64.b64encode(image.getvalue()).decode(),'answer':'A'},
            {'question':'<video 1> What color appears?','options':['Red','Blue'],'video_1':str(video),'answer':'A'}]
        data.write_text('\n'.join(json.dumps(r) for r in records)+'\n')
        os.environ['FIXTURE_API_KEY']='synthetic-test-only'
        spec={'model':{'provider':'qwen','model':'qwen4','base_url':f'http://127.0.0.1:{server.server_port}/v1','key_env':'FIXTURE_API_KEY','eval_type':'openai_api'},
              'recipe':{'max_output_tokens':32,'dataset':'general_vmcq','dataset_args':{'local_path':str(root)},'concurrency':1,'sample_seed':0,'limit':2}}
        config=adapter_config(spec)
        config.work_dir=str(root/'results')
        config.dataset_dir=str(root)
        config.generation_config=config.generation_config.model_copy(update={'stream':False,'max_tokens':32,'temperature':0,'retries':1})
        spec['recipe']['judge']={'model_id':'fixture-judge','api_url':spec['model']['base_url'],'eval_type':'openai_api','key_env':'FIXTURE_API_KEY'}
        judged=adapter_config(spec)
        assert judged.judge.models[0].model_id=='fixture-judge'
        assert 'synthetic-test-only' not in judged.model_dump_json()
        run_task(config)
        assert requests and all(r['model']=='qwen4' for r in requests)
        assert any(part.get('type')=='image_url' for r in requests for m in r['messages'] if isinstance(m.get('content'),list) for part in m['content'])
        assert any(part.get('type')=='video_url' for r in requests for m in r['messages'] if isinstance(m.get('content'),list) for part in m['content'])
        reports=[json.loads(p.read_text()) for p in (root/'results').rglob('*.json') if 'reports' in p.parts]
        assert reports,'no structured score report produced'
        assert any(any(m.get('score')==1 for m in r.get('metrics',[])) for r in reports),reports
        for p in (root/'results').rglob('*'):
            if p.is_file() and p.suffix in ('.json','.yaml','.yml','.log'):
                assert 'synthetic-test-only' not in p.read_text(errors='ignore'),f'key leaked in {p.name}'
        print('PASS real multimodal loader, explicit qwen4 requests, image/video payloads, scorer, report, and secret redaction')
finally:
    server.shutdown();thread.join();server.server_close()
