"use strict";
// Packet capture reader for the ORBIT console's packet viewer. Parses pcap and pcapng files in the
// browser (nothing is uploaded) and decodes Ethernet, Linux cooked, loopback and raw-IP links;
// ARP, IPv4, IPv6, TCP, UDP, ICMP and ICMPv6; and DNS, HTTP/1.x, TLS (SNI and ALPN) and SSH banners.
const packets = (() => {
  const PORTS = {20: "FTP-DATA", 21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP", 53: "DNS", 67: "DHCP", 68: "DHCP", 69: "TFTP",
    80: "HTTP", 110: "POP3", 123: "NTP", 137: "NetBIOS", 138: "NetBIOS", 139: "NetBIOS", 143: "IMAP", 161: "SNMP", 162: "SNMP",
    389: "LDAP", 443: "HTTPS", 445: "SMB", 465: "SMTPS", 514: "Syslog", 587: "SMTP", 631: "IPP", 853: "DNS over TLS",
    993: "IMAPS", 995: "POP3S", 1900: "SSDP", 3306: "MySQL", 3389: "RDP", 5353: "mDNS", 5355: "LLMNR", 5432: "PostgreSQL",
    5900: "VNC", 6379: "Redis", 8080: "HTTP", 8443: "HTTPS"};
  const IP_PROTO = {1: "ICMP", 2: "IGMP", 6: "TCP", 17: "UDP", 47: "GRE", 50: "ESP", 51: "AH", 58: "ICMPv6", 89: "OSPF", 132: "SCTP"};
  const DNS_TYPES = {1: "A", 2: "NS", 5: "CNAME", 6: "SOA", 12: "PTR", 15: "MX", 16: "TXT", 28: "AAAA", 33: "SRV", 64: "SVCB", 65: "HTTPS", 255: "ANY"};
  const DNS_RCODES = {1: "Format error", 2: "Server failure", 3: "No such name", 4: "Not implemented", 5: "Refused"};
  const TLS_VERSIONS = {0x0300: "SSL 3.0", 0x0301: "TLS 1.0", 0x0302: "TLS 1.1", 0x0303: "TLS 1.2", 0x0304: "TLS 1.3"};
  const TLS_CONTENT = {20: "Change Cipher Spec", 21: "Alert", 22: "Handshake", 23: "Application Data"};
  const TLS_HANDSHAKE = {1: "Client Hello", 2: "Server Hello", 4: "New Session Ticket", 8: "Encrypted Extensions", 11: "Certificate",
    12: "Server Key Exchange", 13: "Certificate Request", 14: "Server Hello Done", 15: "Certificate Verify", 16: "Client Key Exchange", 20: "Finished"};
  const ICMP_TYPES = {0: "Echo reply", 3: "Destination unreachable", 5: "Redirect", 8: "Echo request", 11: "Time exceeded"};
  const ICMP6_TYPES = {1: "Destination unreachable", 2: "Packet too big", 3: "Time exceeded", 128: "Echo request", 129: "Echo reply",
    133: "Router solicitation", 134: "Router advertisement", 135: "Neighbor solicitation", 136: "Neighbor advertisement", 137: "Redirect"};
  const ascii = new TextDecoder("latin1");

  // ------------------------------------------------------------ capture files
  function readCapture(buffer, limit = 1_000_000) {
    const bytes = new Uint8Array(buffer);
    if (bytes.length < 24) throw new Error("File is too small to be a packet capture.");
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = view.getUint32(0, false);
    if (magic === 0x0A0D0D0A) return readPcapng(bytes, view, limit);
    const formats = {0xa1b2c3d4: [false, 1e6], 0xd4c3b2a1: [true, 1e6], 0xa1b23c4d: [false, 1e9], 0x4d3cb2a1: [true, 1e9]};
    if (!formats[magic]) throw new Error("Not a pcap or pcapng file. Save captures from Wireshark or tcpdump -w.");
    const [little, units] = formats[magic];
    const linktype = view.getUint32(20, little) & 0x0FFFFFFF;
    const out = [];
    let offset = 24, truncated = false;
    while (offset + 16 <= bytes.length) {
      if (out.length >= limit) { truncated = true; break; }
      const caplen = view.getUint32(offset + 8, little);
      if (offset + 16 + caplen > bytes.length) { truncated = true; break; }
      out.push({time: view.getUint32(offset, little) + view.getUint32(offset + 4, little) / units, length: view.getUint32(offset + 12, little),
                data: bytes.subarray(offset + 16, offset + 16 + caplen), linktype});
      offset += 16 + caplen;
    }
    return {format: units === 1e9 ? "pcap (nanosecond)" : "pcap", packets: out, truncated};
  }

  function readPcapng(bytes, view, limit) {
    const out = [];
    let offset = 0, little = true, interfaces = [], truncated = false;
    while (offset + 12 <= bytes.length) {
      const type = view.getUint32(offset, little);
      if (type === 0x0A0D0D0A) {
        little = view.getUint32(offset + 8, true) === 0x1A2B3C4D;
        interfaces = [];
      }
      const size = view.getUint32(offset + 4, little);
      if (size < 12 || offset + size > bytes.length) { truncated = true; break; }
      if (type === 1) {
        let resolution = 1e6;
        for (let o = offset + 16; o + 4 <= offset + size - 4;) {
          const code = view.getUint16(o, little), length = view.getUint16(o + 2, little);
          if (code === 0) break;
          if (code === 9 && length >= 1) { const v = bytes[o + 4]; resolution = v & 0x80 ? 2 ** (v & 0x7f) : 10 ** v; }
          o += 4 + Math.ceil(length / 4) * 4;
        }
        interfaces.push({linktype: view.getUint16(offset + 8, little), resolution});
      } else if (type === 6 || type === 2 || type === 3) {
        if (out.length >= limit) { truncated = true; break; }
        let iface = 0, time = 0, caplen, length, start;
        if (type === 3) {
          length = view.getUint32(offset + 8, little); start = offset + 12; caplen = Math.min(length, size - 16);
        } else {
          iface = type === 6 ? view.getUint32(offset + 8, little) : view.getUint16(offset + 8, little);
          const units = interfaces[iface]?.resolution || 1e6;
          time = (view.getUint32(offset + 12, little) * 4294967296 + view.getUint32(offset + 16, little)) / units;
          caplen = view.getUint32(offset + 20, little); length = view.getUint32(offset + 24, little); start = offset + 28;
        }
        if (start + caplen <= offset + size) out.push({time, length, data: bytes.subarray(start, start + caplen), linktype: interfaces[iface]?.linktype ?? 1});
      }
      offset += size;
    }
    return {format: "pcapng", packets: out, truncated};
  }

  // ------------------------------------------------------------ helpers
  const mac = (b, o) => Array.from(b.subarray(o, o + 6), x => x.toString(16).padStart(2, "0")).join(":");
  const ipv4 = (b, o) => `${b[o]}.${b[o + 1]}.${b[o + 2]}.${b[o + 3]}`;
  function ipv6(b, o) {
    const groups = [];
    for (let i = 0; i < 8; i++) groups.push(((b[o + 2 * i] << 8) | b[o + 2 * i + 1]).toString(16));
    let best = -1, bestLen = 1;
    for (let i = 0; i < 8;) {
      if (groups[i] !== "0") { i++; continue; }
      let j = i; while (j < 8 && groups[j] === "0") j++;
      if (j - i > bestLen) { best = i; bestLen = j - i; }
      i = j;
    }
    if (best < 0) return groups.join(":");
    return groups.slice(0, best).join(":") + "::" + groups.slice(best + bestLen).join(":");
  }
  const u16 = (b, o) => (b[o] << 8) | b[o + 1];
  const u32 = (b, o) => ((b[o] << 24) >>> 0) + (b[o + 1] << 16) + (b[o + 2] << 8) + b[o + 3];
  const text = (b, o, n) => ascii.decode(b.subarray(o, o + n));

  function dnsName(b, start, offset) {
    const labels = [];
    let o = offset, end = -1, jumps = 0;
    while (o < b.length) {
      const len = b[o];
      if (len === 0) { o++; break; }
      if ((len & 0xc0) === 0xc0) {
        if (o + 1 >= b.length || ++jumps > 20) throw new Error("bad name");
        if (end < 0) end = o + 2;
        o = start + (((len & 0x3f) << 8) | b[o + 1]);
        continue;
      }
      labels.push(text(b, o + 1, len));
      o += len + 1;
    }
    return {name: labels.join(".") || "<root>", next: end < 0 ? o : end};
  }

  // ------------------------------------------------------------ application layer
  function dns(b, layers) {
    const s = 0;
    if (b.length < 12) return null;
    const id = u16(b, s), flags = u16(b, s + 2), qd = u16(b, s + 4), an = u16(b, s + 6);
    const response = !!(flags & 0x8000), rcode = flags & 0xf;
    let o = s + 12;
    const questions = [], answers = [];
    try {
      for (let i = 0; i < qd && i < 20; i++) {
        const q = dnsName(b, s, o); o = q.next;
        questions.push({name: q.name, type: DNS_TYPES[u16(b, o)] || "TYPE" + u16(b, o)}); o += 4;
      }
      for (let i = 0; i < an && i < 40 && o < b.length; i++) {
        const a = dnsName(b, s, o); o = a.next;
        const type = u16(b, o), ttl = u32(b, o + 4), rdlen = u16(b, o + 8), rd = o + 10;
        let value = `${rdlen} bytes`;
        if (type === 1 && rdlen === 4) value = ipv4(b, rd);
        else if (type === 28 && rdlen === 16) value = ipv6(b, rd);
        else if (type === 5 || type === 12 || type === 2) value = dnsName(b, s, rd).name;
        else if (type === 15) value = dnsName(b, s, rd + 2).name;
        answers.push({name: a.name, type: DNS_TYPES[type] || "TYPE" + type, ttl, value});
        o = rd + rdlen;
      }
    } catch { /* malformed or truncated: keep what was read */ }
    const hex = "0x" + id.toString(16).padStart(4, "0");
    const q = questions[0];
    let info = `${response ? "Standard query response" : "Standard query"} ${hex}${q ? ` ${q.type} ${q.name}` : ""}`;
    if (response && rcode) info += ` · ${DNS_RCODES[rcode] || "RCODE " + rcode}`;
    else if (answers.length) info += " · " + answers.slice(0, 3).map(a => `${a.type} ${a.value}`).join(", ") + (answers.length > 3 ? " …" : "");
    layers.push({name: "Domain Name System", fields: [["Transaction ID", hex], ["Type", response ? "Response" : "Query"],
      ...(response ? [["Reply code", rcode ? DNS_RCODES[rcode] || rcode : "No error"]] : []),
      ...questions.map(x => ["Query", `${x.name} (${x.type})`]), ...answers.map(x => ["Answer", `${x.name} ${x.type} ${x.value} (TTL ${x.ttl})`])]});
    return {proto: "DNS", info, dns: {response, questions, answers, rcode}};
  }

  const HTTP_START = /^(?:(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH|CONNECT|TRACE) (\S+) HTTP\/1\.[01]|HTTP\/1\.[01] (\d{3})[^\r\n]*)\r?\n/;
  function http(b, layers) {
    const head = text(b, 0, Math.min(b.length, 2048));
    const start = HTTP_START.exec(head);
    if (!start) return null;
    const lines = head.split(/\r?\n/);
    const fields = [["Start line", lines[0]]];
    const header = {};
    for (const line of lines.slice(1)) {
      if (!line) break;
      const i = line.indexOf(":");
      if (i > 0) { header[line.slice(0, i).toLowerCase()] = line.slice(i + 1).trim(); fields.push([line.slice(0, i), line.slice(i + 1).trim()]); }
    }
    layers.push({name: "Hypertext Transfer Protocol", fields});
    return {proto: "HTTP", info: lines[0] + (header.host && start[1] ? ` · ${header.host}` : ""),
            http: start[1] ? {method: start[1], path: start[2], host: header.host || "", agent: header["user-agent"] || ""} : {status: +start[3]}};
  }

  function tls(b, layers) {
    if (b.length < 6 || !TLS_CONTENT[b[0]] || b[1] !== 3 || b[2] > 4) return null;
    const version = TLS_VERSIONS[u16(b, 1)] || "TLS";
    const fields = [["Content type", TLS_CONTENT[b[0]]], ["Record version", version], ["Length", u16(b, 3)]];
    let info = TLS_CONTENT[b[0]], sni = null, alpn = [];
    if (b[0] === 22) {
      const kind = TLS_HANDSHAKE[b[5]];
      info = kind || "Handshake (encrypted)";
      if (kind) fields.push(["Handshake", kind]);
      if (b[5] === 1 || b[5] === 2) {
        try {
          let o = 5 + 4 + 2 + 32;
          o += 1 + b[o];                                   // session id
          if (b[5] === 1) { o += 2 + u16(b, o); o += 1 + b[o]; } else { fields.push(["Cipher suite", "0x" + u16(b, o).toString(16).padStart(4, "0")]); o += 3; }
          const end = Math.min(b.length, o + 2 + u16(b, o));
          o += 2;
          while (o + 4 <= end) {
            const type = u16(b, o), len = u16(b, o + 2), d = o + 4;
            if (type === 0 && b[5] === 1) sni = text(b, d + 5, u16(b, d + 3));
            if (type === 16) for (let p = d + 2; p < d + len;) { alpn.push(text(b, p + 1, b[p])); p += 1 + b[p]; }
            if (type === 43 && b[5] === 2 && u16(b, d) === 0x0304) fields.push(["Negotiated", "TLS 1.3"]);
            o = d + len;
          }
        } catch { /* truncated hello */ }
        if (sni) { fields.push(["Server name (SNI)", sni]); info += ` · SNI ${sni}`; }
        if (alpn.length) { fields.push(["ALPN", alpn.join(", ")]); info += ` · ${alpn.join(", ")}`; }
      }
    }
    layers.push({name: "Transport Layer Security", fields});
    return {proto: version === "SSL 3.0" ? "SSL" : "TLS", info, sni};
  }

  function application(payload, sport, dport, transport, layers) {
    if (!payload.length) return null;
    const ports = [sport, dport];
    if (transport === "UDP" && ports.some(p => p === 53 || p === 5353 || p === 5355)) {
      const r = dns(payload, layers);
      if (r && ports.includes(5353)) r.proto = "mDNS";
      if (r && ports.includes(5355)) r.proto = "LLMNR";
      if (r) return r;
    }
    if (transport === "TCP") {
      if (ports.includes(53) && payload.length > 14) { const r = dns(payload.subarray(2), layers); if (r) return r; }
      const r = http(payload, layers) || tls(payload, layers);
      if (r) return r;
      if (text(payload, 0, 4) === "SSH-") {
        const banner = text(payload, 0, Math.min(payload.length, 120)).split(/\r?\n/)[0];
        layers.push({name: "SSH", fields: [["Banner", banner]]});
        return {proto: "SSH", info: banner};
      }
    }
    if (transport === "UDP" && ports.includes(443)) return {proto: "QUIC", info: `${payload.length} bytes (encrypted)`};
    const name = PORTS[Math.min(...ports.filter(p => PORTS[p]))];
    return name ? {proto: name, info: `${payload.length} bytes`} : null;
  }

  // ------------------------------------------------------------ decoding
  const TCP_FLAGS = [[0x02, "SYN"], [0x10, "ACK"], [0x08, "PSH"], [0x01, "FIN"], [0x04, "RST"], [0x20, "URG"]];
  function decode(raw, index, t0) {
    const b = raw.data;
    const p = {n: index + 1, time: raw.time - t0, abs: raw.time, length: raw.length, caplen: b.length, data: b,
               src: "", dst: "", proto: "", info: "", layers: [], tags: new Set(), sport: null, dport: null};
    p.layers.push({name: "Frame", fields: [["Number", p.n], ["Arrival", new Date(raw.time * 1000).toISOString()], ["Length", `${raw.length} bytes (${b.length} captured)`]]});
    let o = 0, ether = null;
    try {
      switch (raw.linktype) {
        case 1: {
          if (b.length < 14) throw new Error("short");
          ether = u16(b, 12); o = 14;
          p.layers.push({name: "Ethernet II", fields: [["Source", mac(b, 6)], ["Destination", mac(b, 0)], ["Type", "0x" + ether.toString(16).padStart(4, "0")]]});
          while (ether === 0x8100 || ether === 0x88a8) { p.layers.at(-1).fields.push(["VLAN", u16(b, o) & 0xfff]); ether = u16(b, o + 2); o += 4; }
          p.src = mac(b, 6); p.dst = mac(b, 0); p.tags.add("eth");
          break;
        }
        case 0: case 108: {
          const family = raw.linktype === 108 ? u32(b, 0) : (b[0] || b[1] ? b[0] | (b[1] << 8) : u32(b, 0));
          ether = family === 2 ? 0x0800 : [10, 24, 28, 30].includes(family) ? 0x86dd : null; o = 4;
          p.layers.push({name: "Loopback", fields: [["Family", family]]});
          break;
        }
        case 101: case 12: case 14: case 228: case 229:
          ether = (b[0] >> 4) === 6 ? 0x86dd : 0x0800; break;
        case 113:
          ether = u16(b, 14); o = 16; p.layers.push({name: "Linux cooked capture", fields: [["Protocol", "0x" + ether.toString(16)]]}); break;
        case 276:
          ether = u16(b, 0); o = 20; p.layers.push({name: "Linux cooked capture v2", fields: [["Protocol", "0x" + ether.toString(16)]]}); break;
        default:
          p.proto = "LINK " + raw.linktype; p.info = "Unsupported link type"; return p;
      }
      if (ether === 0x0806) {
        const op = u16(b, o + 6), sha = mac(b, o + 8), spa = ipv4(b, o + 14), tpa = ipv4(b, o + 24);
        p.proto = "ARP"; p.tags.add("arp"); p.src = sha;
        p.info = op === 1 ? `Who has ${tpa}? Tell ${spa}` : op === 2 ? `${spa} is at ${sha}` : `Operation ${op}`;
        p.layers.push({name: "Address Resolution Protocol", fields: [["Operation", op === 1 ? "Request" : op === 2 ? "Reply" : op], ["Sender", `${sha} · ${spa}`], ["Target IP", tpa]]});
        return p;
      }
      let proto, payloadEnd, fragment = false;
      if (ether === 0x0800) {
        const ihl = (b[o] & 0xf) * 4, total = u16(b, o + 2), frag = u16(b, o + 6);
        proto = b[o + 9]; p.src = ipv4(b, o + 12); p.dst = ipv4(b, o + 16);
        fragment = (frag & 0x1fff) !== 0;
        p.layers.push({name: "Internet Protocol version 4", fields: [["Source", p.src], ["Destination", p.dst], ["TTL", b[o + 8]],
          ["Protocol", IP_PROTO[proto] || proto], ["Total length", total], ...(frag & 0x3fff ? [["Fragment", `offset ${(frag & 0x1fff) * 8}${frag & 0x2000 ? ", more" : ""}`]] : [])]});
        p.tags.add("ip").add("ipv4");
        payloadEnd = Math.min(b.length, o + (total || b.length - o)); o += ihl;
      } else if (ether === 0x86dd) {
        proto = b[o + 6]; p.src = ipv6(b, o + 8); p.dst = ipv6(b, o + 24);
        payloadEnd = Math.min(b.length, o + 40 + u16(b, o + 4) || b.length);
        p.layers.push({name: "Internet Protocol version 6", fields: [["Source", p.src], ["Destination", p.dst], ["Hop limit", b[o + 7]], ["Payload length", u16(b, o + 4)]]});
        p.tags.add("ip").add("ipv6");
        o += 40;
        for (let guard = 0; [0, 43, 44, 51, 60].includes(proto) && guard < 8; guard++) {
          const next = b[o];
          if (proto === 44) { fragment = (u16(b, o + 2) & 0xfff8) !== 0; o += 8; }
          else o += proto === 51 ? (b[o + 1] + 2) * 4 : (b[o + 1] + 1) * 8;
          proto = next;
        }
        p.layers.at(-1).fields.push(["Next header", IP_PROTO[proto] || proto]);
      } else {
        p.proto = ether === null ? "Unknown" : "0x" + ether.toString(16).padStart(4, "0"); p.info = "Non-IP frame"; return p;
      }
      p.proto = IP_PROTO[proto] || "IP " + proto;
      if (fragment) { p.info = "Fragmented IP payload"; return p; }
      if (proto === 6) {
        const sport = u16(b, o), dport = u16(b, o + 2), seq = u32(b, o + 4), ack = u32(b, o + 8), off = (b[o + 12] >> 4) * 4, flags = b[o + 13];
        const names = TCP_FLAGS.filter(([bit]) => flags & bit).map(([, n]) => n);
        const payload = b.subarray(o + off, payloadEnd);
        Object.assign(p, {sport, dport, flags: names}); p.tags.add("tcp");
        p.layers.push({name: "Transmission Control Protocol", fields: [["Source port", sport], ["Destination port", dport], ["Flags", names.join(", ") || "none"],
          ["Sequence", seq], ["Acknowledgment", ack], ["Window", u16(b, o + 14)], ["Payload", `${payload.length} bytes`]]});
        p.info = `${sport} → ${dport} [${names.join(", ")}] Seq=${seq}${flags & 0x10 ? " Ack=" + ack : ""} Len=${payload.length}`;
        const app = application(payload, sport, dport, "TCP", p.layers);
        if (app) Object.assign(p, {proto: app.proto, info: app.info, app});
      } else if (proto === 17) {
        const sport = u16(b, o), dport = u16(b, o + 2), payload = b.subarray(o + 8, payloadEnd);
        Object.assign(p, {sport, dport}); p.tags.add("udp");
        p.layers.push({name: "User Datagram Protocol", fields: [["Source port", sport], ["Destination port", dport], ["Length", u16(b, o + 4)]]});
        p.info = `${sport} → ${dport} Len=${payload.length}`;
        const app = application(payload, sport, dport, "UDP", p.layers);
        if (app) Object.assign(p, {proto: app.proto, info: app.info, app});
      } else if (proto === 1 || proto === 58) {
        const names = proto === 1 ? ICMP_TYPES : ICMP6_TYPES;
        p.info = (names[b[o]] || "Type " + b[o]) + (b[o + 1] ? ` (code ${b[o + 1]})` : "");
        if ((proto === 1 && (b[o] === 0 || b[o] === 8)) || (proto === 58 && (b[o] === 128 || b[o] === 129))) p.info += ` id=0x${u16(b, o + 4).toString(16)} seq=${u16(b, o + 6)}`;
        p.tags.add(proto === 1 ? "icmp" : "icmpv6");
        p.layers.push({name: proto === 1 ? "Internet Control Message Protocol" : "ICMPv6", fields: [["Type", p.info], ["Code", b[o + 1]]]});
      } else {
        p.info = `${IP_PROTO[proto] || "Protocol " + proto} payload`;
      }
    } catch {
      p.info = p.info || "Malformed or truncated packet";
    }
    p.tags.add(p.proto.toLowerCase());
    return p;
  }

  // ------------------------------------------------------------ whole capture
  function analyze(buffer, options = {}) {
    const capture = readCapture(buffer, options.limit);
    const t0 = capture.packets.length ? Math.min(...capture.packets.slice(0, 1000).map(p => p.time)) : 0;
    const list = capture.packets.map((raw, i) => decode(raw, i, t0));
    const protocols = new Map(), talkers = new Map(), conversations = new Map(), queries = new Map(), servers = new Map(), requests = [];
    let bytes = 0, first = Infinity, last = -Infinity;
    const bump = (map, key, length) => { const e = map.get(key) || {packets: 0, bytes: 0}; e.packets++; e.bytes += length; map.set(key, e); return e; };
    for (const p of list) {
      bytes += p.length; first = Math.min(first, p.time); last = Math.max(last, p.time);
      bump(protocols, p.proto, p.length);
      if (p.tags.has("ip")) {
        bump(talkers, p.src, p.length); bump(talkers, p.dst, p.length);
        const a = p.sport === null ? p.src : `${p.src}:${p.sport}`, b = p.dport === null ? p.dst : `${p.dst}:${p.dport}`;
        const [x, y] = a < b ? [a, b] : [b, a];
        const transport = p.tags.has("tcp") ? "TCP" : p.tags.has("udp") ? "UDP" : p.proto;
        const conv = bump(conversations, `${transport} ${x} ⇄ ${y}`, p.length);
        Object.assign(conv, {transport, a: x, b: y, start: conv.start ?? p.time, end: p.time, proto: conv.proto && conv.proto !== transport ? conv.proto : p.proto});
      }
      const app = p.app;
      if (app?.dns) {
        for (const q of app.dns.questions) {
          const e = queries.get(q.name) || {name: q.name, types: new Set(), count: 0, answers: new Set(), failed: false};
          e.types.add(q.type); if (!app.dns.response) e.count++;
          if (app.dns.response) { app.dns.answers.forEach(a => ["A", "AAAA", "CNAME"].includes(a.type) && e.answers.add(a.value)); if (app.dns.rcode) e.failed = true; }
          queries.set(q.name, e);
        }
      }
      if (app?.sni) bump(servers, app.sni, p.length).how = "TLS SNI";
      if (app?.http?.method) { requests.push({n: p.n, ...app.http, src: p.src, dst: p.dst}); if (app.http.host) bump(servers, app.http.host, p.length).how = "HTTP Host"; }
    }
    const sorted = (map, key = "bytes") => [...map.entries()].sort((a, b) => b[1][key] - a[1][key]);
    return {
      format: capture.format, truncated: capture.truncated, packets: list, bytes,
      duration: list.length ? last - first : 0,
      protocols: sorted(protocols).map(([name, e]) => ({name, ...e})),
      talkers: sorted(talkers).slice(0, 25).map(([address, e]) => ({address, ...e})),
      conversations: sorted(conversations).map(([key, e]) => ({key, ...e})),
      dns: [...queries.values()].sort((a, b) => b.count - a.count).map(q => ({...q, types: [...q.types], answers: [...q.answers]})),
      servers: sorted(servers, "packets").map(([name, e]) => ({name, ...e})),
      http: requests,
    };
  }

  // ------------------------------------------------------------ display filter
  // Space-separated terms must all match; "or" separates alternatives. Terms: a protocol (tcp, dns, tls, arp…),
  // "port N", "host X", "ip.addr==X", "tcp.port==N", a leading "!" or "not" to negate, or free text.
  function compile(query) {
    const groups = query.trim().toLowerCase().split(/\s+(?:or|\|\|)\s+/).filter(Boolean).map(group => {
      const words = group.replace(/==/g, " == ").split(/\s+/).filter(w => w && w !== "and" && w !== "&&");
      const tests = [];
      for (let i = 0; i < words.length; i++) {
        let negate = false, w = words[i];
        if (w === "not" || w === "!") { negate = true; w = words[++i]; }
        else if (w.startsWith("!")) { negate = true; w = w.slice(1); }
        if (w === undefined) break;
        let test;
        const value = () => (words[i + 1] === "==" ? (i += 2, words[i]) : words[++i]) ?? "";
        if (w === "port" || /^(tcp|udp)\.port$/.test(w)) { const n = +value(); const t = w.split(".")[0]; test = p => (p.sport === n || p.dport === n) && (t === "port" || p.tags.has(t)); }
        else if (w === "host" || w === "ip.addr" || w === "ip") { const v = value(); test = p => p.src.toLowerCase() === v || p.dst.toLowerCase() === v; }
        else if (w === "ip.src") { const v = value(); test = p => p.src.toLowerCase() === v; }
        else if (w === "ip.dst") { const v = value(); test = p => p.dst.toLowerCase() === v; }
        else if (KNOWN.has(w)) test = p => p.tags.has(w);
        else test = p => p.info.toLowerCase().includes(w) || p.src.toLowerCase().includes(w) || p.dst.toLowerCase().includes(w) || p.proto.toLowerCase() === w;
        tests.push(negate ? p => !test(p) : test);
      }
      return p => tests.every(t => t(p));
    });
    return groups.length ? p => groups.some(g => g(p)) : () => true;
  }
  const KNOWN = new Set(["eth", "arp", "ip", "ipv4", "ipv6", "tcp", "udp", "icmp", "icmpv6", "dns", "mdns", "llmnr", "http", "tls", "ssl", "ssh", "quic",
    ...Object.values(PORTS).map(n => n.toLowerCase())]);

  function hexdump(bytes, max = 2048) {
    const lines = [];
    for (let o = 0; o < Math.min(bytes.length, max); o += 16) {
      const row = bytes.subarray(o, Math.min(o + 16, bytes.length));
      const hex = Array.from(row, x => x.toString(16).padStart(2, "0")).join(" ");
      lines.push(`${o.toString(16).padStart(4, "0")}  ${hex.padEnd(47)}  ${Array.from(row, x => x >= 32 && x < 127 ? String.fromCharCode(x) : ".").join("")}`);
    }
    if (bytes.length > max) lines.push(`… ${bytes.length - max} more bytes`);
    return lines.join("\n");
  }

  return {analyze, compile, hexdump};
})();
if (typeof module !== "undefined") module.exports = packets;
