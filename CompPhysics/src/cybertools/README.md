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

Each line contains the source URL, page title and extracted text. Repeat `--keyword` to match any of several terms, or omit it to collect every HTML page visited. The crawler follows links from unmatched pages too. It stays on the starting origin, consults robots.txt and waits at least one second between requests. The limit counts page requests, including redirects. It reads server-supplied HTML, so listings loaded by JavaScript need another data source. For stock quotes and headlines, use the [market scout](../trading/README.md).

## ORBIT intelligence console

Open the crawler's interface from the repository root:

```sh
python3 "CompPhysics/src/cybertools/web/Web Crawler.py" --dashboard
```

The local server prints its address, opens your browser, and stops with Ctrl+C. Enter a target URL, optional keywords and a page budget, then press **Launch crawl**. The default URL crawls a built-in sample site that contains one of each entity type.

| View | What it shows |
| --- | --- |
| **Mission** | The home view: the crawl as a satellite operation around a WebGL Earth. The globe is shaded by the real sun position for the current UTC time and shows the crawler in orbit with a live callout. When a crawl finishes, the target and up to 29 linked domains are resolved with your system's DNS and their servers are placed on the globe with great-circle arcs from the target. Panels show the target's IP, ASN, host organisation and location; crawl pass timing, rate and ETA; crawl, content and network telemetry (response times, data received, hosts and countries); HTTP status counts with a per-page response-time chart; recent pages; an entity donut with discovery depth; a mission stepper; recent events; and a scrolling market tape with 28 instruments (indices, crypto, commodities, FX and large-cap stocks) and sparklines, refreshed every minute. Drag the globe to rotate, scroll to zoom and double-click to resume spinning. |
| **Graph** | Crawled pages and the entities found on them, as a live force-directed graph. Pages are linked to the pages they were discovered from and to everything found on them. Select a node to see its provenance (the pages it was found on), a confidence level based on how many pages confirm it, its attributes, matched passages, discovery trail and connections. **Expand** crawls again from a page or domain and merges the results. Click legend items to hide types, drag nodes, and scroll to zoom. **Export JSON** saves the whole graph. |
| **Reader** | A procedural spider reads each fetched page's extracted text. It walks to every figure (money, percentages, large numbers), entity and keyword in reading order, catches it with a glowing highlight and a pop-up value, and joins repeated values with silk. The side panel holds a live report (catches by type, largest figures, repeated values) and a **Found** list; click a catch and the spider runs back to it. Controls: pause, 0.5–4× speed, **LIVE** (follow the crawl, climbing to each new page as it arrives), previous/next page and **Skip to results**. **Ask** finds the passage that best matches a question, sends the spider there and highlights it in green. Pages with nothing to catch fall back to the opening words of their sentences. Open a page from the graph with **Read with spider**. |
| **Entities** | A table of every entity with type filters, search, and CSV/JSON export. |
| **Sources** | Every page the crawl discovered, with its status, depth, entity count and keyword matches. |
| **Markets** | Live quote cards from the [market scout](../trading/README.md): intraday chart with VWAP, day range, volume, EMAs, RSI, trend and scored headlines. Tickers found during a crawl appear as shortcuts, and ticker nodes in the graph have a **Load market data** button. |
| **Lookup** | Checks one Instagram handle's public profile page with the crawler's robots.txt and HTTPS settings. A restricted or unavailable response leaves account existence unconfirmed. |

During a crawl, the same spider walks across the graph to each page as it is fetched. Its legs are solved with two-bone inverse kinematics and step in an alternating tetrapod gait, following the technique of [lulu38m/spider-crawler (MIT)](https://github.com/lulu38m/spider-crawler) with ORBIT's own implementation. With reduced motion enabled in the operating system, the spider jumps between targets instead of walking.

Entity types are emails (text and `mailto:` links), phone numbers (`tel:` links and international numbers in text), external domains, social accounts (profile links on X, Instagram, Facebook, LinkedIn, GitHub, YouTube, TikTok, Reddit and others), documents (PDF, Office, CSV and ZIP links), IPv4 addresses, stock tickers (`$CASHTAG` or `NASDAQ: XYZ`) and keyword matches. Extraction is pattern-based: check an entity's source before relying on it. Each page contributes at most 40 entities of each type.

Server locations come from [ipwho.is](https://ipwho.is/): only the public IP addresses of resolved servers are sent, and private or local addresses are never looked up. Locations are approximate and often show a CDN or hosting provider rather than the site's owner. The Earth texture is NASA's public-domain "Land Ocean Ice" Blue Marble map in `CompPhysics/resources/textures/`.

The crawler stays on the starting site, consults robots.txt, waits at least one second between requests and reads only server-rendered HTML. A new crawl replaces the graph, and **Expand** adds to it.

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
