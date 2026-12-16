# CyberTools

Security, network, forensics, camera, and file utilities within the same CompPhysics collection. Browse by task below.

From the repository root:

```bash
python3 explore.py list cybertools
python3 explore.py info "cybertools/network/Certificate Expiry Checker.py"
python3 explore.py run "cybertools/network/Certificate Expiry Checker.py" --help
```

Some scripts prompt for inputs; others accept command-line arguments. Read their inputs and source before running file-changing operations.

| Folder | Purpose |
| --- | --- |
| [auth](auth/) | Password generation, JWT inspection and authentication-log utilities |
| [file_ops](file_ops/) | File inventories, duplicate searches, conversion and renaming |
| [forensics](forensics/) | Indicators, filenames and log analysis |
| [integrity_hashing](integrity_hashing/) | File hashes and integrity checks |
| [network](network/) | DNS, certificates, ports and subdomain utilities |
| [osint](osint/) | OSINT helper |
| [vision](vision/README.md) | Camera-based presence detection and pose observations |
| [web](web/) | Web crawler, HTTP headers, URL heuristics and a local server |

Many utilities use only the standard library. Shared dependencies are in [`config/requirements.txt`](../../config/requirements.txt); see [Getting started](../../docs/GETTING_STARTED.md). The pose recorder uses `resources/models/pose_landmarker_lite.task` and stores its default database under `output/data/`.

## Research web crawler

From the repository root, start with a topic page and save matching pages as JSON Lines:

```sh
python3 "CompPhysics/src/cybertools/web/Web Crawler.py" https://www.nasa.gov/aeronautics/ --limit 15 --keyword aircraft > aircraft.jsonl
```

Each line contains the source URL, page title and extracted text. Repeat `--keyword` to match any of several terms, or omit it to collect every HTML page visited. The crawler follows links from unmatched pages too. It stays on the starting origin, consults robots.txt and waits at least one second between requests. The limit counts page requests, including redirects. It reads server-supplied HTML, so listings loaded by JavaScript and live market feeds require another data source.

Open the live discovery map from the repository root:

```sh
python3 "CompPhysics/src/cybertools/web/Web Crawler.py" --dashboard
```

Press **Launch crawl** to explore the built-in aeronautics sample, or enter a public starting URL and your own keywords. Each edge records the first link or redirect through which the crawler discovered a page. Select a node to inspect its trail, highlighted passages, extracted text and original source. The local server prints its address and stops with Ctrl+C. Each new run replaces the previous map.

Select **Username lookup** in the dashboard and enter an Instagram handle, with or without the leading @. Orbit checks the public profile page using the crawler's robots.txt and HTTPS settings. The result includes a direct link and any identifiable profile metadata Instagram serves. A restricted or unavailable response leaves account existence unconfirmed.

### ARGUS spider playground and reader

With Node 24 and Python 3 installed, run these commands from the repository root:

```sh
npm ci --prefix CompPhysics/src/cybertools/web/argus
python3 "CompPhysics/src/cybertools/web/Web Crawler.py" --argus
```

Click anywhere in **Playground** to steer. Use **PDF reader** to open a local text PDF or **Web crawl** to read pages from a ten-request crawl. Set an optional highlight term before opening a document. The reader visits up to 100 keyword and numeric matches per page, falling back to text excerpts when neither appears. Silk connects repeated values or terms on the current page. Use Previous and Next to revisit pages. For image-only pages, use Next to continue. Pause and speed affect playback while extraction can continue.

PDF.js renders one page at a time and supplies the text layer used to locate highlights. Web pages appear in an extracted-text reading view. The local WebSocket adapter streams events from the existing Python crawler. The playground and PDF reader run independently of that adapter. The source and install instructions for PDF.js are available from [Mozilla](https://mozilla.github.io/pdf.js/).

The original ARGUS rig uses a procedural tetrapod gait and analytic two-bone IK. The technical reference was [lulu38m/spider-crawler (MIT)](https://github.com/lulu38m/spider-crawler). ARGUS uses its own implementation.

From the `argus` directory, run `npm test` for the gait checks and `npm run build` for type checking and the production bundle. `npm run preview` serves the build with the local WebSocket adapter.

### Release the spider on an open website

Run `npm run extension` from `CompPhysics/src/cybertools/web/argus` after installing the playground dependencies. In Chrome, open `chrome://extensions`, enable **Developer mode**, choose **Load unpacked**, and select the generated `dist-extension` folder.

Open a website, click **ARGUS Page Spider** in the Extensions menu, and choose **Release spider on this page**. Enter a keyword or phrase and click **Scan page**. Leave the field empty to collect short text excerpts. The spider moves over the rendered page, scrolls to each target and highlights what it collects. **Save JSON** exports up to 100 findings per scan with the matched text, nearby text, title, URL and collection time. Save before closing, navigating away, or starting another scan. Each scan covers the current page's main document. The extension uses the active tab and keeps the findings in memory until you export them.
