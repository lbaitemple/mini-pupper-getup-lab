import {defineConfig} from 'vite';
// Keep Vite workers as ES modules so WASM glue and worker assets can be bundled.
export default defineConfig({worker:{format:'es'}});
