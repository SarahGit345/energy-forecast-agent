// Vite builds and serves the React app in web/client.
// In development, requests to /api and /runs are forwarded to the Node server on port 3001.
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  root: "client",
  plugins: [react()],
  build: { outDir: "../dist", emptyOutDir: true },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://localhost:3001",
      "/runs": "http://localhost:3001",
    },
  },
});
