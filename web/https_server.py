from http.server import HTTPServer, SimpleHTTPRequestHandler
import ssl

HOST = '0.0.0.0'
PORT = 8443

httpd = HTTPServer((HOST, PORT), SimpleHTTPRequestHandler)

context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
context.load_cert_chain(certfile="server.crt", keyfile="server.key")

httpd.socket = context.wrap_socket(httpd.socket, server_side=True)

print(f"HTTPS 服务器启动在 https://{HOST}:{PORT}")
print("浏览器访问: https://39.101.64.179:8443 （会警告，点高级→继续）")
httpd.serve_forever()
