"""Servidor local, sin servicios externos durante el análisis."""
import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from motor import preparar, analizar, ROOT

WEB = ROOT/'web'


def crear_handler(embeddings,bundle):
    class Handler(BaseHTTPRequestHandler):
        def enviar_json(self,obj,status=200):
            data=json.dumps(obj,ensure_ascii=False).encode('utf-8')
            self.send_response(status); self.send_header('Content-Type','application/json; charset=utf-8')
            self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_GET(self):
            if self.path=='/api/metrics':
                return self.enviar_json(bundle['stats'])
            archivos={'/':('index.html','text/html'),'/style.css':('style.css','text/css'),'/app.js':('app.js','application/javascript')}
            if self.path not in archivos:
                return self.send_error(404)
            nombre,tipo=archivos[self.path]; data=(WEB/nombre).read_bytes()
            self.send_response(200); self.send_header('Content-Type',tipo+'; charset=utf-8')
            self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
        def do_POST(self):
            if self.path!='/api/predict': return self.send_error(404)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=40000: return self.enviar_json({'error':'Solicitud inválida.'},400)
                texto=json.loads(self.rfile.read(size)).get('text','')
                if not isinstance(texto,str) or not texto.strip() or len(texto)>4000:
                    return self.enviar_json({'error':'Ingresa entre 1 y 4000 caracteres.'},400)
                resultado=analizar(texto,embeddings,bundle)
                return self.enviar_json(resultado,422 if 'error' in resultado else 200)
            except (ValueError,TypeError,AttributeError):
                return self.enviar_json({'error':'Solicitud inválida.'},400)
    return Handler


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--retrain',action='store_true'); parser.add_argument('--no-browser',action='store_true'); parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args(); embeddings,bundle=preparar(args.retrain)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),crear_handler(embeddings,bundle))
    url=f'http://127.0.0.1:{args.port}'
    print(f'\nSpamGuard listo: {url}\nCtrl+C para cerrar.',flush=True)
    if not args.no_browser: threading.Timer(.5,lambda:webbrowser.open(url)).start()
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()

if __name__=='__main__': main()
