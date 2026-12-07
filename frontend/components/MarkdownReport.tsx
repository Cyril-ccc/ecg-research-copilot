import React from "react";

function renderInline(text: string): React.ReactNode[] {
  const tokens: React.ReactNode[] = [];
  const regex = /(`[^`]+`|\*\*[^*]+\*\*)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let keyIdx = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      tokens.push(text.slice(lastIndex, match.index));
    }
    const raw = match[0];
    if (raw.startsWith("`") && raw.endsWith("`")) {
      tokens.push(<code key={`c-${keyIdx++}`}>{raw.slice(1, -1)}</code>);
    } else if (raw.startsWith("**") && raw.endsWith("**")) {
      tokens.push(<strong key={`b-${keyIdx++}`}>{raw.slice(2, -2)}</strong>);
    }
    lastIndex = regex.lastIndex;
  }
  if (lastIndex < text.length) {
    tokens.push(text.slice(lastIndex));
  }
  return tokens;
}

export function MarkdownReport({ content }: { content: string }) {
  const lines = content.replace(/\r\n/g, "\n").split("\n");
  const blocks: React.ReactNode[] = [];
  let i = 0;
  let keyCounter = 0;

  while (i < lines.length) {
    const trimmed = lines[i].trim();
    if (!trimmed) {
      i += 1;
      continue;
    }

    if (trimmed.startsWith("### ")) {
      blocks.push(<h3 key={`h3-${keyCounter++}`}>{renderInline(trimmed.slice(4))}</h3>);
      i += 1;
      continue;
    }
    if (trimmed.startsWith("## ")) {
      blocks.push(<h2 key={`h2-${keyCounter++}`}>{renderInline(trimmed.slice(3))}</h2>);
      i += 1;
      continue;
    }
    if (trimmed.startsWith("# ")) {
      blocks.push(<h1 key={`h1-${keyCounter++}`}>{renderInline(trimmed.slice(2))}</h1>);
      i += 1;
      continue;
    }
    if (trimmed.startsWith("> ")) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith("> ")) {
        quoteLines.push(lines[i].trim().slice(2));
        i += 1;
      }
      blocks.push(
        <blockquote key={`q-${keyCounter++}`}>{renderInline(quoteLines.join(" "))}</blockquote>,
      );
      continue;
    }
    if (/^[-*]\s+/.test(trimmed)) {
      const items: React.ReactNode[] = [];
      while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
        const lineText = lines[i].trim().replace(/^[-*]\s+/, "");
        items.push(<li key={`li-${keyCounter++}`}>{renderInline(lineText)}</li>);
        i += 1;
      }
      blocks.push(<ul key={`ul-${keyCounter++}`}>{items}</ul>);
      continue;
    }
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: React.ReactNode[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        const lineText = lines[i].trim().replace(/^\d+\.\s+/, "");
        items.push(<li key={`oli-${keyCounter++}`}>{renderInline(lineText)}</li>);
        i += 1;
      }
      blocks.push(<ol key={`ol-${keyCounter++}`}>{items}</ol>);
      continue;
    }

    blocks.push(<p key={`p-${keyCounter++}`}>{renderInline(trimmed)}</p>);
    i += 1;
  }

  return <div className="md-body">{blocks}</div>;
}
