'use strict';
let readingEpoch = 0, readingTimer = null, readingCourse = null, readingLesson = null, readingKey = null;

function stopLessonReader() {
  readingEpoch++; clearTimeout(readingTimer);
  readingCourse = readingLesson = readingKey = null;
}

function appendTextNode(text, parent) {
  if (!text) return;
  if (typeof document !== 'undefined' && typeof document.createTextNode === 'function') {
    parent.append(document.createTextNode(text));
  } else {
    el('span', text, parent);
  }
}

function renderMathElement(expr, parent, displayMode) {
  const holder = el(displayMode ? 'div' : 'span', null, parent);
  holder.className = displayMode ? 'reading-math-block' : 'reading-math-inline';
  const katexLib = typeof window !== 'undefined' ? window.katex : null;
  if (katexLib && typeof katexLib.render === 'function') {
    try {
      katexLib.render(expr, holder, { displayMode: !!displayMode, throwOnError: false });
      return holder;
    } catch (_err) {
      holder.replaceChildren();
    }
  }
  el('code', expr, holder).className = displayMode ? 'reading-math-source' : 'reading-inline-math-source';
  return holder;
}

function renderInlineStudyText(text, parent, className = 'reading-prose') {
  const raw = String(text ?? '');
  const hasInlineToken = /(\$[^$\n]+\$|`[^`\n]+`)/.test(raw);
  if (!hasInlineToken) {
    const p = el('p', raw, parent);
    p.className = className;
    return;
  }
  const p = el('p', null, parent);
  p.className = className;
  const pattern = /(\$(?!\s)([^$\n]+?)(?<!\s)\$|`([^`\n]+)`)/g;
  let lastIdx = 0;
  let match;
  while ((match = pattern.exec(raw)) !== null) {
    if (match.index > lastIdx) {
      appendTextNode(raw.slice(lastIdx, match.index), p);
    }
    if (match[2] !== undefined) {
      renderMathElement(match[2], p, false);
    } else if (match[3] !== undefined) {
      el('code', match[3], p).className = 'reading-inline-code';
    }
    lastIdx = match.index + match[0].length;
  }
  if (lastIdx < raw.length) {
    appendTextNode(raw.slice(lastIdx), p);
  }
}

function parseTableRow(line) {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map(cell => cell.trim());
}

function isTableSeparator(line) {
  const trimmed = line.trim();
  return /^\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$/.test(trimmed);
}

function renderMarkdownSegment(segment, parent, className = 'reading-prose') {
  const text = String(segment ?? '').trim();
  if (!text) return;

  // Handle display math blocks ($$...$$ or \[...\]) safely
  const mathSplit = text.split(/(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])/g);
  for (const part of mathSplit) {
    if (!part) continue;
    const trimmed = part.trim();
    if (!trimmed) continue;
    if (trimmed.startsWith('$$') && trimmed.endsWith('$$') && trimmed.length > 4) {
      renderMathElement(trimmed.slice(2, -2).trim(), parent, true);
      continue;
    }
    if (trimmed.startsWith('\\[') && trimmed.endsWith('\\]') && trimmed.length > 4) {
      renderMathElement(trimmed.slice(2, -2).trim(), parent, true);
      continue;
    }

    // Handle Markdown tables and paragraphs line by line
    const lines = part.split(/\r?\n/);
    let buffer = [];
    const flushBuffer = () => {
      const joined = buffer.join('\n').trim();
      buffer = [];
      if (joined) renderInlineStudyText(joined, parent, className);
    };

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      if (line.trim().startsWith('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        flushBuffer();
        const wrap = el('div', null, parent);
        wrap.className = 'reading-table-wrap';
        const table = el('table', null, wrap);
        table.className = 'reading-table';
        const thead = el('thead', null, table);
        const hrow = el('tr', null, thead);
        for (const h of parseTableRow(line)) {
          el('th', h, hrow);
        }
        const tbody = el('tbody', null, table);
        i += 2;
        while (i < lines.length && lines[i].trim().startsWith('|')) {
          const brow = el('tr', null, tbody);
          for (const cell of parseTableRow(lines[i])) {
            el('td', cell, brow);
          }
          i++;
        }
        i--;
      } else {
        buffer.push(line);
      }
    }
    flushBuffer();
  }
}

function renderStudyMarkdown(text, parent, className = 'reading-prose') {
  const raw = String(text ?? '');
  if (!raw) return;
  const hasBlockSyntax = /```|^\|.*\|\s*$|\$\$|\\\[|(\$[^$\n]+\$|`[^`\n]+`)/m.test(raw);
  if (!hasBlockSyntax) {
    const p = el('p', raw, parent);
    p.className = className;
    return;
  }
  const fenceRegex = /```([a-zA-Z0-9_+-]*)[ \t]*\r?\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match;
  while ((match = fenceRegex.exec(raw)) !== null) {
    if (match.index > lastIndex) {
      renderMarkdownSegment(raw.slice(lastIndex, match.index), parent, className);
    }
    const lang = (match[1] || 'code').trim();
    const wrap = el('div', null, parent);
    wrap.className = 'reading-code-block';
    const header = el('div', lang, wrap);
    header.className = 'reading-code-header';
    const pre = el('pre', null, wrap);
    pre.className = 'reading-code';
    const code = el('code', match[2].replace(/\n$/, ''), pre);
    if (lang) code.className = `language-${lang}`;
    lastIndex = match.index + match[0].length;
  }
  if (lastIndex < raw.length) {
    renderMarkdownSegment(raw.slice(lastIndex), parent, className);
  }
}

async function loadWrittenLesson(courseId, lessonId) {
  stopLessonReader();
  readingCourse = courseId; readingLesson = lessonId;
  $('writtenLesson').replaceChildren(); $('readingStatus').textContent = 'Loading reviewed lesson content\u2026';
  await refreshWrittenLesson(readingEpoch);
}

async function refreshWrittenLesson(epoch = readingEpoch) {
  const courseId = readingCourse, lessonId = readingLesson;
  if (!courseId || !lessonId || $('player').hidden) return;
  clearTimeout(readingTimer);
  try {
    const [summary, content] = await Promise.all([
      api(`/courses/${courseId}/lesson-content`), api(`/courses/${courseId}/lessons/${lessonId}/content`)
    ]);
    if (epoch !== readingEpoch || courseId !== current || $('player').hidden) return;
    $('readingProgress').textContent = `${summary.ready}/${summary.total} lessons ready to study.`;
    for (const item of summary.lessons) {
      const button = $(`player-nav-${item.lesson_id}`); if (!button) continue;
      let badge = button.querySelector('.lesson-content-status');
      if (!badge) { badge = el('span', null, button); badge.className = 'lesson-content-status'; }
      badge.textContent = item.status.replaceAll('_',' ');
    }
    const key = JSON.stringify([content.version_id, content.status, content.newer_draft, content.latest_status, content.job_status]);
    if (key !== readingKey) { renderWrittenLesson(content); readingKey = key; }
    if (summary.busy) readingTimer = setTimeout(() => refreshWrittenLesson(epoch), 2000);
  } catch (error) {
    if (epoch === readingEpoch) $('readingStatus').textContent = `Reading status unavailable: ${error.message}. Use Refresh to retry.`;
  }
}

function renderWrittenLesson(content) {
  const root = $('writtenLesson'); root.replaceChildren();
  const messages = {
    pending:'This lesson is not yet generated.',
    generating:'This lesson is queued or being generated. Completed lessons remain ready to study.',
    needs_review:'This lesson draft needs verification before being shown as study material.',
    failed:'Automatic lesson generation did not complete cleanly. Other ready lessons remain available.'
  };
  if (content.status !== 'ready') { $('readingStatus').textContent = messages[content.status] || 'No ready lesson content is available.'; return; }
  $('readingStatus').textContent = `Version ${content.version_number} \u00b7 ${content.estimated_minutes} minutes${content.newer_draft ? ` \u00b7 Newer draft: ${content.latest_status.toLowerCase().replaceAll('_',' ')}.` : ''}`;
  const toc = el('nav', null, root); toc.setAttribute('aria-label','Lesson sections');
  for (const [index, section] of content.sections.entries()) {
    const id = `reading-section-${index}`;
    const link = el('a', section.heading, toc); link.href = '#'+id;
    const block = el('section', null, root); block.id = id;
    el('h4', section.heading, block);
    renderStudyMarkdown(section.explanation, block, 'reading-prose');
    if (section.key_points?.length) {
      const list = el('ul', null, block); for (const point of section.key_points) el('li',point,list);
    }
    for (const example of section.examples || []) { el('h5','Example',block); renderStudyMarkdown(example, block, 'reading-prose'); }
    const check = section.comprehension_check;
    if (check) {
      el('h5','Check your understanding',block); renderStudyMarkdown(check.question, block, 'reading-prose');
      const answer = el('details',null,block); el('summary','Show answer',answer); renderStudyMarkdown(check.answer, answer, 'reading-prose');
    }
    for (const chunkId of section.source_chunk_ids || []) {
      const ref = content.source_refs.find(item => item.chunk_id === chunkId); if (!ref) continue;
      const source = el('details',null,block);
      el('summary',`${ref.filename} \u00b7 page ${ref.page_number} \u00b7 source v${ref.source_version}`,source);
      renderStudyMarkdown(ref.text, source, 'reading-prose');
    }
  }
}

$('refreshWrittenLesson').onclick = action(() => refreshWrittenLesson());
