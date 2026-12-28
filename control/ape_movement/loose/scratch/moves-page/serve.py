# pages of the test folders, wrapped as the publisher wraps them
import http.server,sys,os
S=sys.argv[1];R=''
H=b'<!doctype html><html><head><meta charset=utf8><meta name=viewport content="width=device-width,initial-scale=1,viewport-fit=cover"><style>:root{color-scheme:light}body{margin:0;font:14px system-ui}[hidden]{display:none!important}</style></head><body>'
D=dict(test=S+'/test/out',empty=R+'.cache/work/worldmodel/moves_ready',pass_=S+'/gate/all there/out')
class Q(http.server.SimpleHTTPRequestHandler):
    def translate_path(self,p):
        a=p.split('?')[0].strip('/').split('/');return os.path.join(D.get(a[0],'/nowhere'),*a[1:])
    def do_GET(self):
        a=self.path.split('?')[0]
        if a.endswith('/'):
            b=H+open(R+'control/wbc/worldmodel/moves_page/index.html','rb').read()+b'</body></html>';self.send_response(200);self.send_header('content-type','text/html');self.end_headers();self.wfile.write(b)
        else:super().do_GET()
    def log_message(self,*a):pass
http.server.ThreadingHTTPServer(('127.0.0.1',8932),Q).serve_forever()
