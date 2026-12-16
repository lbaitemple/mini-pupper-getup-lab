import {defineConfig} from 'vite';
import {fileURLToPath} from 'node:url';
const entry=p=>fileURLToPath(new URL(p,import.meta.url));
export default defineConfig({base:'./',worker:{format:'es'},build:{rollupOptions:{input:{home:entry('./index.html'),webgpu:entry('./webgpu/index.html'),classic:entry('./classic/index.html')}}}});
