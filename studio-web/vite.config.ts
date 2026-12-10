import http from "node:http";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const apiTarget = process.env.MORPH_API_URL || "http://127.0.0.1:8643";
// Python's BaseHTTPRequestHandler speaks HTTP/1.0 and closes each connection;
// disable Node's default keepAlive agent so http-proxy never reuses a closing socket.
const proxyAgent = new http.Agent({ keepAlive: false });

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: apiTarget,
        changeOrigin: false,
        agent: proxyAgent,
        timeout: 0,
        proxyTimeout: 0,
      },
    },
  },
});
