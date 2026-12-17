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

## ORBIT cyber intelligence console

Open the crawler's interface from the repository root:

```sh
python3 "CompPhysics/src/cybertools/web/Web Crawler.py" --dashboard
```

The local server opens your browser at http://orbit.localhost:7777 and stops with Ctrl+C. Chrome, Edge and Firefox send any `.localhost` name to your own computer without setup; in Safari, use http://127.0.0.1:7777 (also printed). If port 7777 is taken, the server picks a free port and prints it. ORBIT combines OSINT crawling, a security toolkit and market data in one console. Enter a target URL, optional keywords and a page budget, then press **Launch crawl**. The default URL crawls a built-in sample site that contains one of each entity type.

| View | What it shows |
| --- | --- |
| **Mission** | The home view: the crawl as a satellite operation around a WebGL Earth. The globe is shaded by the real sun position for the current UTC time and shows the crawler satellite (CRAWLER-01) in orbit with a live callout and a ground track, alongside four more satellites on polar, inclined, low and high orbits. When a crawl finishes, the target and up to 29 linked domains are resolved with your system's DNS and their servers are placed on the globe with great-circle arcs from the target. Panels show the target's IP, ASN, host organisation and location; crawl pass timing, rate and ETA; crawl, content and network telemetry (response times, data received, hosts and countries); HTTP status counts with a per-page response-time chart; recent pages; an entity donut with discovery depth; a mission stepper; recent events; and a scrolling market tape with 28 instruments (indices, crypto, commodities, FX and large-cap stocks) and sparklines, refreshed every minute. Drag the globe to rotate, scroll to zoom and double-click to resume spinning. |
| **Graph** | Crawled pages and the entities found on them, as a live force-directed graph. Pages are linked to the pages they were discovered from and to everything found on them. Select a node to see its provenance (the pages it was found on), a confidence level based on how many pages confirm it, its attributes, matched passages, discovery trail and connections. **Expand** crawls again from a page or domain and merges the results. Click legend items to hide types, drag nodes, and scroll to zoom. **Export JSON** saves the whole graph. |
| **Reader** | A procedural spider reads each fetched page's extracted text. It walks to every figure (money, percentages, large numbers), entity and keyword in reading order, catches it with a glowing highlight and a pop-up value, and joins repeated values with silk. The side panel holds a live report (catches by type, largest figures, repeated values) and a **Found** list; click a catch and the spider runs back to it. Controls: pause, 0.5–4× speed, **LIVE** (follow the crawl, climbing to each new page as it arrives), previous/next page and **Skip to results**. **Ask** finds the passage that best matches a question, sends the spider there and highlights it in green. Pages with nothing to catch fall back to the opening words of their sentences. Open a page from the graph with **Read with spider**. |
| **Security** | A 15-tool security toolkit for recon, OSINT, traffic analysis, threat intelligence and crypto (see below). Pages, domains and emails in the graph have an **Audit security** button. |
| **Entities** | A table of every entity with type filters, search, and CSV/JSON export. |
| **Sources** | Every page the crawl discovered, with its status, depth, entity count and keyword matches. |
| **Markets** | A heatmap board with tabs for crypto (24 coins, with the crypto Fear & Greed index), cybersecurity stocks, crypto stocks and ETFs, mega caps, semiconductors, finance, energy, ETFs and macro. Each tile shows price, daily change and an intraday sparkline, and the board refreshes every minute; click a tile to add it to the watchlist. Watchlist cards from the [market scout](../trading/README.md) show an intraday chart with VWAP, day range, volume, EMAs, RSI, trend and scored headlines. Tickers found during a crawl appear as shortcuts, and ticker nodes in the graph have a **Load market data** button. |
| **Footprint** | Checks where one of your own usernames (or a brand you manage) is registered, across up to about 1,450 sites merged from the WhatsMyName, Sherlock and Maigret lists, streaming results as they arrive. Found accounts appear as cards by category, with privacy and account-deletion links for major platforms; unregistered and unverifiable sites are listed separately, and results export as CSV or JSON. **Check lookalikes** tests a dozen near-identical handles (o→0, l→1, separators, “official”) on ten major platforms to spot impersonation. A breaches panel opens Have I Been Pwned and links to the password audit. See below. |

The header's **THREAT** level counts additions to CISA's Known Exploited Vulnerabilities catalog in the last seven days (low up to 5, guarded up to 12, elevated up to 25, high above). Click it for the feed.

### Footprint

The scan requires confirming that the username is yours or your organisation's. It sends one request per site to the public profile URL from three open site lists, fetched from GitHub and cached for a day; adult, dating and gambling sites are skipped, and a site in more than one list is checked once.

| Depth | Lists | Sites | Time |
| --- | --- | --- | --- |
| Quick | [WhatsMyName](https://github.com/WebBreacher/WhatsMyName) (CC BY-SA 4.0) | about 620 | about 1 minute |
| Standard | adds [Sherlock](https://github.com/sherlock-project/sherlock) (MIT) | about 860 | about 1½ minutes |
| Deep (default) | adds the ranked, enabled sites of [Maigret](https://github.com/soxoj/maigret) (MIT) | about 1,450 | about 2½ minutes |

A site's answer is **found** or **not registered** only when the page matches that site's detection rule, and each rule is tested both ways before it is trusted: "found" only counts if the site does not also report a random unused name as taken, and "not registered" only counts if the site still recognises one of its known accounts (sites that put every profile behind a login, such as Instagram and X, would otherwise report every name as free). Sites that time out or refuse the first request get one slower retry at the end. Everything else is **unverified**: open those links to check by hand. The scan only asks whether a profile page exists; it does not read or store anything from the profiles.

### Hunt

**Hunt** (lime in the rail) organises authorised testing: bug bounty programs and lab machines such as Hack The Box. Everything is stored in your browser's local storage; **Export everything** saves a JSON backup and **Import JSON** restores it.

- **Programs & scope.** Add a program (platform, page, rules to remember) and paste its in-scope and out-of-scope lists, one per line: `example.com` (that host only), `*.example.com` (its subdomains), IPv4 addresses, CIDR ranges or URLs. Out-of-scope rules always win, and anything not listed counts as out of scope. Unrecognised lines are underlined. The header shows the active program and checks any target as you type.
- **Scope guard.** While it is on, every tool that sends traffic to a target's own servers (site audit headers and TLS, tech fingerprint, port check, crawls, Recon's web check) refuses targets outside the active program's scope and says which rule decided it. Lookups in third-party sources (certificate logs, public DNS, the Internet Archive, registries, the NVD) don't touch the target, so they are allowed. Lab machine IPs and localhost are always allowed.
- **Recon.** For the active program: names from certificate-transparency logs, sorted by scope (staging- and admin-looking names flagged), DNS resolution and network owner for up to 100 in-scope hosts, and the domain's archive history. If the program allows automated requests, it can also send one HTTPS request per in-scope host to read its status, title and technologies. Out-of-scope names are listed but never contacted. Each row links to the site audit, Wayback history or a new finding; results export as CSV.
- **Boxes.** One card per lab machine (IP, hostname, OS, difficulty, platform) with a Recon → Foothold → User → Root progress track and user and root flags. Paste or open your own nmap output (normal `-oN`, grepable `-oG` or XML `-oX`) to fill in the services. **Known CVEs** searches the NVD for each product and version, ranking actively exploited ones (CISA KEV) first. The box also keeps notes and credentials (local only), copies the `/etc/hosts` line, and exports a Markdown write-up.
- **Findings.** Write up each issue with a CVSS 3.1 calculator (live score, severity and vector string), weakness (common CWEs suggested), asset (checked against scope), summary, steps to reproduce, impact, fix and status. **Copy report** gives Markdown ready for HackerOne, Bugcrowd or Intigriti.

The command palette has Hunt commands too: `scope app.example.com`, `box <name>`, `new finding` and `recon`.

### Security toolkit

| Tool | What it does | Where data comes from |
| --- | --- | --- |
| **Site audit** | Grades a domain from A+ to F: security headers (HSTS, CSP, frame, MIME, referrer, permissions and opener policies), cookie flags, version disclosure, HTTP-to-HTTPS redirect, `security.txt`, TLS certificate and protocol, DNS records, SPF, DMARC, DNSSEC, CAA and registration age. Lists findings by severity with fixes, and exports JSON or a Markdown report. | The site itself, Cloudflare DNS over HTTPS, the registry's RDAP server (from IANA's bootstrap list) |
| **Host lookup** | Like `dig`, `host` and `whois`: every common DNS record (A, AAAA, CNAME, MX, NS, TXT, SOA, CAA) with TTLs for a domain, or the reverse-DNS name for an IP, plus the network owner (ASN, organisation, ISP, location). Click an address to pivot to it, or jump to the other tools for the same domain. | Cloudflare DNS over HTTPS, ipwho.is |
| **Tech fingerprint** | Like WhatWeb: recognises about 55 technologies (web servers, CDNs and firewalls, hosting, languages, frameworks, CMSs, JavaScript libraries, analytics) from response headers, cookie names and page source, with versions where they are published. Flags version disclosure and jQuery before 3.5. | One ordinary request for the home page |
| **Wayback history** | Home-page captures per year, the oldest and latest snapshots, up to 2,000 archived URLs by type (pages, documents, data, scripts, archives) with links to each snapshot, and every host the archive has seen under the domain. | Internet Archive CDX index (can take up to a minute) |
| **Packet viewer** | Like Wireshark: opens `.pcap` and `.pcapng` captures (Ethernet, Linux cooked, loopback and raw-IP links, up to 300 MB) and decodes ARP, IPv4/IPv6, TCP, UDP, ICMP, DNS, HTTP/1.x, TLS (server name and ALPN) and SSH banners. Shows a protocol breakdown, top talkers, servers contacted, DNS queries and conversations, plus a packet list with display filters (`tcp port 443`, `host 10.0.0.2`, `dns or arp`, `!tcp`), decoded layers and a hex dump. Record a capture with Wireshark or `sudo tcpdump -i en0 -w capture.pcap`. | Runs in the browser; the file is never uploaded |
| **Subdomains** | Lists names from certificate-transparency logs, flags staging- and admin-looking hosts, and resolves up to 40 at a time to IPs, countries and networks. | crt.sh, falling back to Cert Spotter; ipwho.is for locations |
| **Port check** | TCP connect test of 24 common service ports, flagging risky exposed services such as RDP, SMB, Telnet and databases. | Direct connections; requires confirming that you are authorised to test the host |
| **Exploited now** | CISA's Known Exploited Vulnerabilities catalog, newest first, with ransomware flags and patch deadlines; searchable. | CISA KEV feed (cached for six hours) |
| **CVE search** | Looks up a CVE ID or searches by product, newest first, with CVSS score, vector, CWE and an "exploited in the wild" flag. | NIST NVD API 2.0 (about five requests per 30 seconds without a key) |
| **IOC extractor** | Pulls URLs, IPs, domains, emails, MD5/SHA-1/SHA-256 hashes, CVEs, MITRE ATT&CK IDs and Bitcoin/Ethereum addresses from pasted text, understands defanged input and exports CSV. | Runs in the browser |
| **Password audit** | Entropy and pattern analysis (common passwords, leetspeak, sequences, years) with crack-time estimates, plus a breach check. | Have I Been Pwned range API: only the first five characters of the password's SHA-1 hash leave the browser |
| **Generator** | Random passwords and passphrases from `crypto.getRandomValues`. | Runs in the browser |
| **Hash lab** | MD5, SHA-1, SHA-256, SHA-384 and SHA-512 of text or files (up to 512 MB), checksum verification, and a hash-format identifier. | Runs in the browser |
| **JWT decoder** | Decodes header and claims, shows expiry times, warns about `alg: none`, remote key headers, missing expiry and sensitive claims, and verifies HS256/384/512 signatures. | Runs in the browser |
| **Encoder** | Base64, URL, hex, HTML entities, ROT13, binary, defang/refang, JSON pretty-print and Unix time, chained with **Use output as input**. | Runs in the browser |

Everything except the port check is passive: it reads what a site already publishes or queries public databases. Use the port check only on hosts you own or have written permission to test; probing other people's systems can be illegal. Audit grades are heuristics for comparing configurations, not a penetration test.

Press **⌘K** (Ctrl+K on Windows and Linux), or click **Commands** in the header, for the command palette: type a view, a tool or an action, and add a target to run it at once, such as `audit example.com`, `cve log4j`, `lookup 1.1.1.1`, `crawl example.com`, `quote NVDA` or `footprint jane_doe` (Footprint still asks you to confirm the username is yours). Long-running jobs (crawls, Footprint scans, lookalike checks and the network tools) pop a notification when they finish, with a button back to the result if you have moved on.

Motion follows events rather than looping for decoration: views slide in as you switch, panels arrive in a short stagger, headings decode, numbers count up to their new values, and cards tilt and light up under the pointer. Footprint shows a radar while it scans: every account found lands as a blip in its category's sector and flies down to its card, and when the scan ends the blips stay as a labelled map (hover a blip for the site, click it to jump to the card). The site audit stamps its final grade, the port check draws a sonar ring with beams to open ports, the packet viewer adds a traffic-over-time chart by protocol, and new linked hosts launch as arcs across the globe.

The console opens with a short boot sequence once per browser session (click or press a key to skip). Each view has its own colour (Mission violet, Graph green, Reader orange, Security magenta, Entities yellow, Sources teal, Markets white, Footprint rose), shown in the side rail and used for that view's buttons and highlights. The tab icon and the rail logo are animated (the globe turns and a satellite circles it; the tab icon's ring pulses during a crawl). With reduced motion enabled in the operating system, it skips the boot sequence, logo glitch and all of the animations above.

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
