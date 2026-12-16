import { defineConfig } from "vite";
export default defineConfig({
  publicDir: "extension",
  build: {
    outDir: "dist-extension",
    lib: {
      entry: "src/page-spider.ts",
      name: "ArgusPage",
      formats: ["iife"],
      fileName: () => "page.js",
    },
  },
});
