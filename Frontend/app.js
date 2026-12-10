'use strict';
const $ = id => document.getElementById(id);
let token = '', current = null, design = null, sources = [], concepts = [], timer = null;
let playerLessons = [], activeLessonIndex = 0, activeVideoUrl = null, activeCaptionsUrl = null;
const videoWatchLogged = {};
const videoWatchTracker = {};
let uploadBudget = null;

function notice(message) { $('notice').textContent = message; }

async function api(path, options = {}) {
  const headers = {...options.headers};
  if (token) headers.Authorization = `Bearer ${token}`;
  if (options.body && !(options.body instanceof FormData)) headers['Content-Type'] = 'application/json';
  const response = await fetch(`/api/v1${path}`, {...options, headers});
  const data = await response.json();
  if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
  return data;
}

function action(fn) {
  return async event => {
    event?.preventDefault();
    notice('');
    try { await fn(event); } catch (error) { notice(error.message); }
  };
}

function el(tag, text, parent) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  parent?.append(node);
  return node;
}

async function authenticate(register) {
  const values = Object.fromEntries(new FormData($('login')));
  if (register) await api('/auth/register', {method:'POST', body:JSON.stringify(values)});
  const result = await api('/auth/login', {method:'POST', body:JSON.stringify({email:values.email,password:values.password})});
  token = result.access_token;
  $('login').reset();
  $('auth').hidden = true;
  $('logout').hidden = false;
  await list();
}

$('login').onsubmit = action(() => authenticate(false));
$('register').onclick = action(() => authenticate(true));
$('logout').onclick = () => {
  stopLessonReader();
  token = ''; current = null; clearTimeout(timer);
  cleanVideoResources();
  $('auth').hidden = false;
  $('studio').hidden = $('workspace').hidden = $('player').hidden = $('assessmentView').hidden = $('dashboardView').hidden = $('logout').hidden = true;
  notice('Signed out');
};

async function list() {
  stopLessonReader();
  clearTimeout(timer); current = null;
  cleanVideoResources();
  $('player').hidden = $('workspace').hidden = $('assessmentView').hidden = $('dashboardView').hidden = true;
  $('studio').hidden = false;
  const courses = await api('/courses?limit=100');
  $('courses').replaceChildren();
  if (!courses.length) el('p','No courses yet. Create your first course below.',$('courses'));
  for (const course of courses) {
    const button = el('button',`${course.title} · ${course.status}`,$('courses'));
    button.className = 'course';
    button.onclick = action(() => open(course.id));
  }
}

$('refresh').onclick = action(list);
$('back').onclick = action(list);
$('create').onsubmit = action(async () => {
  const course = await api('/courses',{method:'POST',body:JSON.stringify(Object.fromEntries(new FormData($('create'))))});
  $('create').reset();
  await open(course.id);
});

async function open(id) {
  clearTimeout(timer); current = id;
  uploadBudget = null;
  $('upload').reset();
  updateUploadSelection();
  cleanVideoResources();
  $('studio').hidden = $('player').hidden = $('assessmentView').hidden = $('dashboardView').hidden = true;
  $('workspace').hidden = false;
  $('review').hidden = true;
  await refresh();
}

async function refresh() {
  const id = current; if (!id) return;
  if (typeof refreshActivity === 'function') refreshActivity(id);
  const [course, docs, status, budget, pages] = await Promise.all([
    api(`/courses/${id}`),
    api(`/courses/${id}/documents`),
    api(`/courses/${id}/workflow`),
    api(`/courses/${id}/documents/summary`),
    api(`/courses/${id}/pages`)
  ]);
  if (id !== current) return;
  $('courseTitle').textContent = course.title;
  renderPages(pages, id, course.status);
  if (course.status !== 'APPROVED') $('review').hidden = true;
  $('courseState').textContent = course.status === 'APPROVED' ? 'Course ready · Interactive learning enabled' : course.status;
  $('documents').replaceChildren();
  uploadBudget = budget;
  $('uploadLimits').textContent = `Up to ${budget.max_files} English PDFs, ${budget.max_pages} total pages, and ${budget.max_file_size_bytes / 1048576} MB per file. Native, scanned and mixed pages are supported. Password-protected PDFs are unsupported; uncertain extraction requires review.`;
  $('uploadCounts').textContent = `${budget.total_files}/${budget.max_files} PDFs · ${budget.total_pages}/${budget.max_pages} active pages${budget.proposed_total_pages !== budget.total_pages ? ` · ${budget.proposed_total_pages} pages with pending replacements` : ''}`;
  $('uploadReason').textContent = budget.reason;
  for (const doc of docs) {
    const row = el('li',`${doc.filename} — ${doc.page_count} pages · source v${doc.source_version} · ${doc.upload_status}`, $('documents'));
    if (doc.pending_version) el('p', `Replacement v${doc.pending_version} is pending reprocessing. ${doc.affected_lesson_ids.length} lessons may be affected; current lessons still use v${doc.source_version}.`, row);
    if (budget.can_remove) {
      const remove = el('button', 'Remove', row);
      remove.type = 'button';
      remove.onclick = action(async () => {
        await api(`/courses/${id}/documents/${doc.id}`, {method:'DELETE'});
        await refresh();
      });
    }
    if (budget.can_replace) {
      const label = el('label', 'Replace PDF ', row);
      const picker = el('input', null, label);
      picker.type = 'file'; picker.accept = 'application/pdf,.pdf';
      picker.onchange = action(async () => {
        if (!picker.files.length) return;
        const file = picker.files[0];
        if (file.size > budget.max_file_size_bytes) throw Error('Replacement exceeds the per-file size limit.');
        const data = new FormData(); data.append('file', file);
        const result = await api(`/courses/${id}/documents/${doc.id}`, {method:'PUT', body:data});
        await refresh();
        notice(result.pending_reprocessing ? 'New source revision saved. Existing lessons and citations remain on the active source until reprocessing.' : 'Source replaced.');
      });
    }
    const history = el('button', 'Source versions', row);
    history.type = 'button';
    const historyList = el('ul', null, row);
    history.onclick = action(async () => {
      const versions = await api(`/courses/${id}/documents/${doc.id}/versions`);
      historyList.replaceChildren();
      for (const version of versions) {
        const item = el('li', `v${version.version_number}: ${version.filename} · ${version.page_count} pages · ${version.state}`, historyList);
        for (const lessonId of version.affected_lesson_ids) {
          const lesson = design?.modules?.flatMap(module => module.lessons).find(lesson => lesson.lesson_id === lessonId || lesson.id === lessonId);
          el('p', `Affected lesson: ${lesson?.title || lessonId}`, item);
        }
      }
    });
  }
  updateUploadSelection();
  $('upload').hidden = !['DRAFT','UPLOADED'].includes(course.status);
  $('process').hidden = course.status !== 'UPLOADED';
  $('retry').hidden = course.status !== 'FAILED';
  $('progress').value = status.progress_percentage;
  $('progressText').textContent = `${status.completed_tasks}/${status.total_tasks} processing tasks completed. ${course.status === 'FAILED' ? 'Processing failed; review sources and retry.' : ''}`;
  $('tasks').replaceChildren();
  for (const task of status.tasks) el('li',`${task.task_type}: ${task.status} · ${Math.min(task.retry_count,2)} retries${task.error_log ? ' · '+task.error_log : ''}`,$('tasks'));

  $('approvedActions').hidden = (course.status !== 'APPROVED');

  if (course.status === 'APPROVED') {
    [design,sources,concepts] = await Promise.all([
      api(`/courses/${id}/outline`),
      api(`/courses/${id}/sources`),
      api(`/courses/${id}/concepts`)
    ]);
    if (id !== current) return;
    render();
    $('review').hidden = false;
  }
  if (pages.busy || ['EXTRACTING','EXTRACTED','DESIGNING_COURSE'].includes(course.status)) {
    timer = setTimeout(() => refresh().catch(error => notice(error.message)), 1500);
  }
}

const pageDrafts = new Map();
function renderPages(result, courseId, status) {
  $('pageProgress').max = Math.max(1, result.total_pages);
  $('pageProgress').value = result.completed_pages;
  $('pageProgressText').textContent = `${result.completed_pages}/${result.total_pages} source pages saved · ${result.needs_review} need review. This counts saved extraction results, not outline generation.`;
  $('reprocessPages').hidden = status !== 'FAILED';
  $('reprocessPages').disabled = result.busy || result.needs_review > 0;
  $('pagePreviews').replaceChildren();
  for (const page of result.pages) {
    const draftKey = `${page.id}:${page.source_version}:${page.correction_version}`;
    const draft = pageDrafts.get(draftKey);
    const box = el('details', null, $('pagePreviews'));
    el('summary', `${page.filename} · page ${page.page_number} · source v${page.source_version} · ${page.classification}${page.needs_review ? ' — NEEDS REVIEW' : ''}${page.corrected ? ` · correction ${page.correction_version}` : ''}`, box);
    el('p', `Method: ${page.method}. Confidence: ${page.confidence == null ? 'unavailable' : Math.round(page.confidence * 100) + '%'}.`, box);
    const warnings = Object.entries(page.quality_flags).filter(([key, value]) => value === true && key !== 'manually_reviewed').map(([key]) => key.replaceAll('_', ' '));
    if (warnings.length) el('p', `Extraction warnings: ${warnings.join(', ')}${page.corrected ? ' (manually reviewed)' : ''}`, box);
    const original = el('details', null, box);
    el('summary', 'Original extracted text', original);
    el('pre', page.original_text || '(No text extracted)', original);
    const label = el('label', 'Reviewed page text', box);
    const input = el('textarea', null, label);
    input.value = draft?.text ?? page.text; input.rows = 8; input.maxLength = 200000; input.disabled = !result.can_correct;
    const blankLabel = el('label', ' Confirm this page has no usable text ', box);
    const blank = el('input', null, blankLabel); blank.type = 'checkbox'; blank.disabled = !result.can_correct;
    blank.checked = draft?.blank ?? false;
    input.oninput = blank.onchange = () => pageDrafts.set(draftKey, {text:input.value, blank:blank.checked});
    const save = el('button', 'Save reviewed text', box); save.type = 'button'; save.disabled = !result.can_correct;
    save.onclick = action(async () => {
      await api(`/courses/${courseId}/pages/${page.id}`, {method:'PATCH', body:JSON.stringify({text:input.value,
        source_version:page.source_version, correction_version:page.correction_version, confirm_blank:blank.checked})});
      pageDrafts.delete(draftKey);
      await refresh(); notice('Correction saved. Reprocess after reviewing all flagged pages.');
    });
    if (page.correction_history.length) {
      const history = el('details', null, box); el('summary', 'Correction history', history);
      for (const entry of page.correction_history) { el('p', `Correction ${entry.version} · ${entry.saved_at}`, history); el('pre', entry.text || '(Confirmed blank)', history); }
    }
  }
}

$('reprocessPages').onclick = action(async () => {
  await api(`/courses/${current}/process`, {method:'POST'});
  await refresh();
});

$('upload').onsubmit = action(async () => {
  const files = $('files').files;
  const reason = uploadSelectionError();
  if (reason) throw Error(reason);
  const data = new FormData();
  for (const file of files) data.append('files', file);
  await api(`/courses/${current}/documents`, {method:'POST', body:data});
  $('upload').reset();
  await refresh();
  notice('PDFs saved. Start processing when all sources are uploaded.');
});

function uploadSelectionError() {
  if (!uploadBudget) return 'Upload limits are loading.';
  const files = Array.from($('files').files);
  if (!files.length) return 'Select one or more PDF files.';
  if (!uploadBudget.can_upload) return uploadBudget.reason || 'Uploads are closed.';
  if (files.length + uploadBudget.total_files > uploadBudget.max_files) return `Only ${Math.max(0, uploadBudget.max_files - uploadBudget.total_files)} file slots remain. Remove or replace an existing PDF.`;
  if (files.some(file => !file.name.toLowerCase().endsWith('.pdf'))) return 'Only PDF files are supported.';
  if (files.some(file => file.size > uploadBudget.max_file_size_bytes)) return 'A selected file exceeds the per-file size limit.';
  return '';
}

function updateUploadSelection() {
  const reason = uploadSelectionError();
  $('selectionSummary').textContent = `${$('files').files.length} selected. ${reason || 'Page totals will be checked before saving.'}`;
  $('uploadSubmit').disabled = Boolean(reason);
}
$('files').onchange = updateUploadSelection;

async function process() {
  await api(`/courses/${current}/process`, {method:'POST'});
  await refresh();
}
$('process').onclick = $('retry').onclick = action(process);

function render() {
  $('editTitle').textContent = design.course_title;
  $('description').textContent = design.description;
  $('modules').replaceChildren();
  design.modules.forEach((module,mi) => {
    const box = el('section', null, $('modules'));
    el('h3', `Module ${mi+1}: ${module.title}`, box);
    if (module.description) el('p', module.description, box);
    module.lessons.forEach((lesson,li) => {
      const card = el('div', null, box);
      card.className = 'lesson';
      el('h4', `Lesson ${li+1}: ${lesson.title} (${lesson.estimated_minutes} min)`, card);
      if (lesson.learning_objectives?.length) {
        const objList = el('ul', null, card);
        for (const obj of lesson.learning_objectives) el('li', obj, objList);
      }
      el('p', 'Concepts: ' + lesson.target_concept_ids.map(id => concepts.find(c=>c.id===id)?.name || id).join(' → '), card);
      for (const id of lesson.source_chunk_ids) {
        const source = sources.find(s=>s.id===id);
        if (!source) continue;
        const detail = el('details', null, card);
        el('summary', `${source.filename} · Page ${source.page_number}`, detail);
        el('p', source.text, detail);
      }
    });
  });
}

// ══════════════════════════════════════════════════════════════════════
// WBS 4.4: LESSON PLAYER, TUTOR CHAT & SOURCE EVIDENCE DISPLAY
// ══════════════════════════════════════════════════════════════════════

function cleanVideoResources() {
  const video = $('videoElement');
  if (video) {
    video.pause();
    video.removeAttribute('src');
    video.load();
    for (const track of video.querySelectorAll('track')) track.remove();
  }
  if (activeVideoUrl) { URL.revokeObjectURL(activeVideoUrl); activeVideoUrl = null; }
  if (activeCaptionsUrl) { URL.revokeObjectURL(activeCaptionsUrl); activeCaptionsUrl = null; }
}

async function openPlayer() {
  clearTimeout(timer);
  [design, sources, concepts] = await Promise.all([
    api(`/courses/${current}/outline`),
    api(`/courses/${current}/sources`),
    api(`/courses/${current}/concepts`)
  ]);

  // Preload logged events to mark completed videos
  try {
    const events = await api(`/events/course/${current}?limit=100`);
    for (const ev of events) {
      if (ev.event_type === 'VIDEO_WATCHED' && ev.lesson_id) {
        if (ev.payload?.completed || (ev.payload?.total_duration > 0 && (ev.payload.seconds_watched / ev.payload.total_duration) >= 0.8)) {
          videoWatchLogged[ev.lesson_id] = true;
        }
      }
    }
  } catch (_) {}

  // Flatten lessons for sequence navigation
  playerLessons = [];
  design.modules.forEach((mod, mi) => {
    mod.lessons.forEach((les, li) => {
      playerLessons.push({
        ...les,
        moduleId: mod.id,
        moduleIndex: mi + 1,
        moduleTitle: mod.title,
        lessonNum: li + 1
      });
    });
  });

  if (!playerLessons.length) throw Error('No lessons available in this course outline.');

  $('workspace').hidden = $('assessmentView').hidden = $('dashboardView').hidden = true;
  $('player').hidden = false;
  $('playerCourseTitle').textContent = design.course_title;
  $('playerCourseStatus').textContent = 'APPROVED';

  renderPlayerSidebar();
  activeLessonIndex = 0;
  await selectLesson(0);
}

function exitPlayer() {
  stopLessonReader();
  cleanVideoResources();
  $('player').hidden = $('assessmentView').hidden = $('dashboardView').hidden = true;
  $('workspace').hidden = false;
  refresh().catch(err => notice(err.message));
}

$('startLearning').onclick = action(openPlayer);
$('exitPlayer').onclick = action(exitPlayer);

function renderPlayerSidebar() {
  const container = $('playerLessonsList');
  container.replaceChildren();

  let globalIdx = 0;
  design.modules.forEach((mod, mi) => {
    const modBox = el('div', null, container);
    modBox.className = 'player-module-group';
    el('div', `Module ${mi + 1}: ${mod.title}`, modBox).className = 'player-module-heading';

    mod.lessons.forEach(les => {
      const idx = globalIdx;
      const btn = el('button', null, modBox);
      btn.type = 'button';
      btn.className = 'player-lesson-item' + (idx === activeLessonIndex ? ' active' : '');
      btn.id = `player-nav-${les.id}`;

      const titleSpan = el('span', `${les.lesson_sequence}. ${les.title}`, btn);
      titleSpan.className = 'lesson-nav-title';

      const isWatched = videoWatchLogged[les.id];
      const badge = el('span', `${isWatched ? '✓' : '▶'} ${les.estimated_minutes || 10}m`, btn);
      badge.className = 'lesson-nav-badge' + (isWatched ? ' watched' : '');

      btn.onclick = action(async () => {
        if (activeLessonIndex === idx) return;
        await selectLesson(idx);
      });
      globalIdx++;
    });
  });
}

function updateSidebarWatchStatus() {
  playerLessons.forEach(les => {
    const btn = $(`player-nav-${les.id}`);
    if (btn) {
      const badge = btn.querySelector('.lesson-nav-badge');
      if (badge && videoWatchLogged[les.id]) {
        badge.textContent = `✓ ${les.estimated_minutes || 10}m`;
        badge.classList.add('watched');
      }
    }
  });
}

async function selectLesson(index) {
  if (index < 0 || index >= playerLessons.length) return;
  activeLessonIndex = index;
  const lesson = playerLessons[index];

  // Update active sidebar highlighting
  document.querySelectorAll('.player-lesson-item').forEach((btn, i) => {
    btn.classList.toggle('active', i === index);
  });

  // Prev / Next button state
  $('prevLessonBtn').disabled = (index === 0);
  $('nextLessonBtn').disabled = (index === playerLessons.length - 1);

  // Lesson header info
  $('playerLessonBadge').textContent = `Module ${lesson.moduleIndex} • Lesson ${lesson.lessonNum}`;
  $('playerLessonTitle').textContent = lesson.title;
  $('playerLessonMeta').textContent = `Estimated duration: ~${lesson.estimated_minutes || 10} min • ${lesson.learning_objectives.length} objectives • ${lesson.target_concept_ids.length} key concepts`;

  // Learning objectives
  $('playerObjectivesList').replaceChildren();
  for (const obj of lesson.learning_objectives) {
    el('li', obj, $('playerObjectivesList'));
  }

  // Key concepts tags
  $('playerConceptsTags').replaceChildren();
  const lessonConcepts = lesson.target_concept_ids.map(cid => concepts.find(c => c.id === cid) || { id: cid, name: cid });
  for (const c of lessonConcepts) {
    const tag = el('span', c.name, $('playerConceptsTags'));
    tag.className = 'concept-tag';
  }

  // Render grounding passages in Source Display
  renderLessonSourcePassages(lesson);

  // Render quick prompts in Tutor
  renderTutorSuggestions(lesson, lessonConcepts);

  // Load video stream & subtitles
  await Promise.all([loadVideoForLesson(lesson.id), loadWrittenLesson(current, lesson.id)]);
}

$('prevLessonBtn').onclick = action(async () => {
  if (activeLessonIndex > 0) await selectLesson(activeLessonIndex - 1);
});
$('nextLessonBtn').onclick = action(async () => {
  if (activeLessonIndex < playerLessons.length - 1) await selectLesson(activeLessonIndex + 1);
});

async function loadVideoForLesson(lessonId) {
  cleanVideoResources();
  const video = $('videoElement');
  const currentLesson = playerLessons[activeLessonIndex];

  try {
    const asset = await api(`/courses/${current}/lessons/${lessonId}/video`);
    // Fetch video blob with Authorization header
    const vRes = await fetch(`/api/v1/courses/${current}/lessons/${lessonId}/video/stream`, {
      headers: { Authorization: `Bearer ${token}` }
    });
    if (!vRes.ok) {
      let detail = `Failed to stream video (HTTP ${vRes.status})`;
      try {
        const errBody = await vRes.json();
        if (errBody && typeof errBody.detail === 'string') detail = errBody.detail;
      } catch (_) {}
      throw Error(detail);
    }
    const vBlob = await vRes.blob();
    activeVideoUrl = URL.createObjectURL(vBlob);
    video.src = activeVideoUrl;

    // Fetch captions
    try {
      const cRes = await fetch(`/api/v1/courses/${current}/lessons/${lessonId}/video/captions`, {
        headers: { Authorization: `Bearer ${token}` }
      });
      if (cRes.ok) {
        const cBlob = await cRes.blob();
        activeCaptionsUrl = URL.createObjectURL(cBlob);
        const track = document.createElement('track');
        track.kind = 'subtitles';
        track.label = 'English';
        track.srclang = 'en';
        track.src = activeCaptionsUrl;
        track.default = true;
        video.appendChild(track);
        if (video.textTracks && video.textTracks[0]) {
          video.textTracks[0].mode = 'showing';
        }
      }
    } catch (_) {}

    $('noVideoOverlay').hidden = true;
    if (asset.is_stale || asset.status === 'stale') {
      $('regenerateVideoBtn').hidden = false;
      $('regenerateVideoBtn').disabled = false;
      $('videoWatchStatus').textContent = `Stale video (${Math.round(asset.duration_seconds || 60)}s) • ${asset.stale_reason || 'Based on an earlier lesson version'}`;
    } else {
      $('regenerateVideoBtn').hidden = true;
      $('videoWatchStatus').textContent = videoWatchLogged[lessonId]
        ? '✓ Video completed (progress recorded)'
        : `Duration: ${Math.round(asset.duration_seconds || 60)}s • Play to record completion`;
    }
  } catch (err) {
    const errMsg = (err && err.message) ? err.message : 'Unable to load lesson video';
    $('noVideoOverlay').hidden = false;
    $('regenerateVideoBtn').hidden = true;
    $('noVideoMsg').textContent = `Video unavailable for "${currentLesson.title}": ${errMsg}`;
    $('generateVideoBtn').disabled = false;
    $('generateVideoBtn').textContent = 'Generate Lesson Video (TTS & Slides)';
    $('videoWatchStatus').textContent = errMsg;
  }
}

async function triggerCurrentLessonVideo(btn) {
  const currentLesson = playerLessons[activeLessonIndex];
  if (!currentLesson || !currentLesson.id) throw Error('Cannot generate video: Lesson ID is missing.');
  btn.disabled = true;
  btn.textContent = 'Generating video (TTS & Slides)... Please wait.';
  notice(`Generating video for "${currentLesson.title}"... This may take up to a minute.`);
  try {
    const courseId = current;
    const job = await api(`/courses/${courseId}/generate-videos?lesson_id=${currentLesson.id}`, { method: 'POST' });
    await waitForJob(courseId, job.job_id);
    notice(`Video for "${currentLesson.title}" generated successfully!`);
    await loadVideoForLesson(currentLesson.id);
  } catch (err) {
    btn.disabled = false;
    btn.textContent = 'Retry Video Generation';
    $('noVideoMsg').textContent = `Video generation failed for "${currentLesson.title}": ${err.message}`;
    $('videoWatchStatus').textContent = `Video generation failed: ${err.message}`;
    throw err;
  }
}
$('generateVideoBtn').onclick = action(() => triggerCurrentLessonVideo($('generateVideoBtn')));
$('regenerateVideoBtn').onclick = action(() => triggerCurrentLessonVideo($('regenerateVideoBtn')));

async function waitForJob(courseId, jobId) {
  while (true) {
    const job = await api(`/courses/${courseId}/jobs/${jobId}`);
    if (job.status === 'COMPLETED') return job;
    if (job.status === 'FAILED' || job.status === 'CANCELLED') {
      throw Error(job.error_message || 'Generation cancelled.');
    }
    await new Promise(resolve => setTimeout(resolve, 1000));
  }
}

function getWatchTracker(lessonId) {
  if (!videoWatchTracker[lessonId]) {
    videoWatchTracker[lessonId] = { ranges: [], lastTime: null };
  }
  return videoWatchTracker[lessonId];
}

function mergeWatchedIntervals(ranges) {
  if (!ranges.length) return [];
  const sorted = ranges
    .map(r => [Math.max(0, r[0]), Math.max(0, r[1])])
    .filter(r => r[1] > r[0])
    .sort((a, b) => a[0] - b[0]);
  if (!sorted.length) return [];
  const merged = [sorted[0]];
  for (let i = 1; i < sorted.length; i++) {
    const prev = merged[merged.length - 1];
    const curr = sorted[i];
    if (curr[0] <= prev[1]) {
      prev[1] = Math.max(prev[1], curr[1]);
    } else {
      merged.push(curr);
    }
  }
  return merged;
}

function getUniqueWatchedSeconds(lessonId, videoEl) {
  const tracker = getWatchTracker(lessonId);
  const intervals = [...tracker.ranges];
  if (videoEl && videoEl.played && typeof videoEl.played.length === 'number') {
    for (let i = 0; i < videoEl.played.length; i++) {
      intervals.push([videoEl.played.start(i), videoEl.played.end(i)]);
    }
  }
  const merged = mergeWatchedIntervals(intervals);
  return merged.reduce((sum, [s, e]) => sum + (e - s), 0);
}

function recordWatchProgressTick(lessonId, currentTime, duration, paused = false, videoEl = null) {
  const tracker = getWatchTracker(lessonId);
  if (paused || !Number.isFinite(currentTime) || !Number.isFinite(duration) || duration <= 0) {
    tracker.lastTime = null;
    return { uniqueSeconds: getUniqueWatchedSeconds(lessonId, videoEl), qualified: false };
  }

  if (tracker.lastTime !== null) {
    const delta = currentTime - tracker.lastTime;
    // Ignore backward seeks and forward jumps > 2s to prevent seek-ahead spoofing
    if (delta > 0 && delta <= 2.0) {
      tracker.ranges = mergeWatchedIntervals([...tracker.ranges, [tracker.lastTime, currentTime]]);
    }
  }
  tracker.lastTime = currentTime;

  const uniqueSeconds = getUniqueWatchedSeconds(lessonId, videoEl);
  const qualified = (uniqueSeconds / duration) >= 0.8;
  return { uniqueSeconds, qualified };
}

// Telemetry: Record VIDEO_WATCHED event
async function recordVideoWatched(lessonId, uniqueWatchedSeconds = null) {
  if (videoWatchLogged[lessonId]) return;
  const video = $('videoElement');
  const dur = Math.round(video.duration || 60);
  const watched = Math.round(
    uniqueWatchedSeconds != null ? uniqueWatchedSeconds : getUniqueWatchedSeconds(lessonId, video)
  );
  if (dur > 0 && (watched / dur) < 0.8) return;
  try {
    await api('/events', {
      method: 'POST',
      body: JSON.stringify({
        course_id: current,
        lesson_id: lessonId,
        event_type: 'VIDEO_WATCHED',
        payload: {
          completed: true,
          seconds_watched: watched,
          total_duration: dur
        }
      })
    });
    videoWatchLogged[lessonId] = true;
    $('videoWatchStatus').textContent = '✓ Video completed (progress recorded)';
    updateSidebarWatchStatus();
    const les = playerLessons[activeLessonIndex];
    notice(`Progress recorded: Completed video for "${les ? les.title : 'lesson'}"`);
  } catch (err) {
    console.error('Failed to record VIDEO_WATCHED event:', err);
  }
}

$('videoElement').onseeking = () => {
  const les = playerLessons[activeLessonIndex];
  if (les) getWatchTracker(les.id).lastTime = null;
};

$('videoElement').onended = () => {
  const v = $('videoElement');
  const les = playerLessons[activeLessonIndex];
  if (!les || videoWatchLogged[les.id] || !v.duration) return;
  const watched = getUniqueWatchedSeconds(les.id, v);
  if ((watched / v.duration) >= 0.8) {
    recordVideoWatched(les.id, watched);
  }
};

$('videoElement').ontimeupdate = () => {
  const v = $('videoElement');
  const les = playerLessons[activeLessonIndex];
  if (!les || videoWatchLogged[les.id] || !v.duration) return;
  const { uniqueSeconds, qualified } = recordWatchProgressTick(
    les.id,
    v.currentTime,
    v.duration,
    Boolean(v.paused),
    v
  );
  if (qualified) {
    recordVideoWatched(les.id, uniqueSeconds);
  }
};

// ══════════════════════════════════════════════════════════════════════
// SOURCE EVIDENCE DISPLAY
// ══════════════════════════════════════════════════════════════════════

function renderLessonSourcePassages(lesson) {
  const container = $('lessonSourceChunks');
  container.replaceChildren();

  const matching = (lesson.source_chunk_ids || [])
    .map(id => sources.find(s => s.id === id))
    .filter(Boolean);

  if (!matching.length) {
    el('p', 'No direct source chunks mapped to this lesson.', container).className = 'no-source-msg';
    return;
  }

  matching.forEach(s => {
    const card = el('div', null, container);
    card.className = 'source-card';
    card.id = `chunk-${s.id}`;

    const head = el('div', null, card);
    head.className = 'source-card-header';
    el('strong', `📄 ${s.filename}`, head);
    el('span', `Page ${s.page_number}`, head).className = 'page-tag';

    el('p', s.text, card).className = 'source-card-text';

    card.onclick = () => {
      displayActiveCitation({
        document_name: s.filename,
        page_number: s.page_number,
        matched_text_excerpt: s.text,
        chunk_id: s.id
      });
    };
  });
}

function displayActiveCitation(citation) {
  const box = $('activeCitationBox');
  $('citationDocHeader').textContent = `📄 Document: ${citation.document_name}`;
  $('citationExcerpt').textContent = `“${citation.matched_text_excerpt}”`;
  $('citationPage').textContent = `Physical Page: ${citation.page_number}${citation.chunk_id ? ` • Chunk: ${citation.chunk_id}` : ''}`;
  box.hidden = false;
  box.classList.remove('highlight-pulse');
  void box.offsetWidth;
  box.classList.add('highlight-pulse');
  box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// ══════════════════════════════════════════════════════════════════════
// AI TUTOR CHAT (CONTRACT 4 COMPLIANCE)
// ══════════════════════════════════════════════════════════════════════

function renderTutorSuggestions(lesson, lessonConcepts) {
  const container = $('tutorSuggestions');
  container.replaceChildren();

  const prompts = [
    `Summarize the key ideas in ${lesson.title}`,
    ...lessonConcepts.slice(0, 2).map(c => `What is ${c.name}?`),
    ...(lesson.learning_objectives.length ? [`How do I ${lesson.learning_objectives[0].toLowerCase()}?`] : [])
  ];

  prompts.slice(0, 3).forEach(promptText => {
    const chip = el('button', promptText, container);
    chip.type = 'button';
    chip.className = 'prompt-chip';
    chip.onclick = () => {
      $('tutorInput').value = promptText;
      submitTutorQuery(promptText);
    };
  });
}

function appendChatBubble(role, text) {
  const chat = $('chatMessages');
  const bubble = el('div', null, chat);
  bubble.className = `chat-bubble chat-${role}`;

  const roleLabel = el('div', role === 'user' ? 'You' : (role === 'system' ? 'Status' : 'AI Tutor'), bubble);
  roleLabel.className = 'chat-role-label';

  const content = el('div', text, bubble);
  content.className = 'chat-content';

  chat.scrollTop = chat.scrollHeight;
  return bubble;
}

function appendTutorResponse(tutorRes) {
  const chat = $('chatMessages');
  const bubble = el('div', null, chat);
  bubble.className = 'chat-bubble chat-tutor';

  const roleLabel = el('div', 'AI Tutor', bubble);
  roleLabel.className = 'chat-role-label';

  if (tutorRes.is_abstention) {
    const alertBox = el('div', null, bubble);
    alertBox.className = 'abstention-alert';
    el('strong', '⚠️ Out of Scope / Missing Evidence', alertBox);
    el('p', tutorRes.abstention_reason || 'This question cannot be grounded in the uploaded course documents.', alertBox);
  }

  if (typeof renderStudyMarkdown === 'function') {
    const ansBox = el('div', null, bubble);
    ansBox.className = 'tutor-answer-text';
    renderStudyMarkdown(tutorRes.answer, ansBox, 'tutor-answer-prose');
  } else {
    const ansP = el('p', tutorRes.answer, bubble);
    ansP.className = 'tutor-answer-text';
  }

  const metaRow = el('div', null, bubble);
  metaRow.className = 'tutor-meta-row';

  const scorePct = Math.round(tutorRes.confidence_score * 100);
  const confBadge = el('span', `🎯 Confidence: ${scorePct}%`, metaRow);
  confBadge.className = 'confidence-pill ' + (scorePct >= 70 ? 'conf-high' : (scorePct >= 40 ? 'conf-med' : 'conf-low'));

  if (tutorRes.citations && tutorRes.citations.length > 0) {
    const citBox = el('div', null, bubble);
    citBox.className = 'citations-container';
    el('strong', 'Evidence & Citations:', citBox);

    const pillsRow = el('div', null, citBox);
    pillsRow.className = 'citation-pills-row';

    tutorRes.citations.forEach(cit => {
      const btn = el('button', `📄 ${cit.document_name} • p.${cit.page_number}`, pillsRow);
      btn.type = 'button';
      btn.className = 'citation-pill';
      btn.title = `Click to inspect passage: "${cit.matched_text_excerpt.slice(0, 80)}..."`;
      btn.onclick = () => displayActiveCitation(cit);
    });
  }

  chat.scrollTop = chat.scrollHeight;
  return bubble;
}

async function submitTutorQuery(queryText) {
  const query = (queryText || $('tutorInput').value).trim();
  if (!query) return;
  $('tutorInput').value = '';

  const currentLesson = playerLessons[activeLessonIndex];
  appendChatBubble('user', query);
  const loading = appendChatBubble('system', 'Searching course materials & verifying citations...');

  try {
    const payload = {
      query: query,
      lesson_id: currentLesson ? currentLesson.id : null,
      top_k: 3
    };
    const response = await api(`/courses/${current}/tutor/query`, {
      method: 'POST',
      body: JSON.stringify(payload)
    });
    loading.remove();
    appendTutorResponse(response);
  } catch (err) {
    loading.remove();
    appendChatBubble('system', `Error: ${err.message}`);
  }
}

$('tutorForm').onsubmit = action(async (e) => {
  e.preventDefault();
  await submitTutorQuery();
});

// ══════════════════════════════════════════════════════════════════════
// WBS 5.5: QUIZ & PRACTICAL ASSESSMENT VIEW
// ══════════════════════════════════════════════════════════════════════

let currentQuizData = null;
let currentExerciseData = null;

async function openAssessmentView(lesson) {
  cleanVideoResources();
  $('player').hidden = $('workspace').hidden = $('dashboardView').hidden = true;
  $('assessmentView').hidden = false;

  $('assessmentLessonTitle').textContent = `Assessment: ${lesson.title}`;
  $('assessmentLessonBadge').textContent = `Module ${lesson.moduleIndex} • Lesson ${lesson.lessonNum}`;

  activateAssessmentTab('quiz');
  await loadQuizForLesson(lesson.id);
  await loadExerciseForLesson(lesson.id);
}

function activateAssessmentTab(tabName) {
  if (tabName === 'quiz') {
    $('quizTabBtn').classList.add('active');
    $('exerciseTabBtn').classList.remove('active');
    $('quizTabContent').hidden = false;
    $('exerciseTabContent').hidden = true;
  } else {
    $('exerciseTabBtn').classList.add('active');
    $('quizTabBtn').classList.remove('active');
    $('exerciseTabContent').hidden = false;
    $('quizTabContent').hidden = true;
  }
}

$('quizTabBtn').onclick = () => activateAssessmentTab('quiz');
$('exerciseTabBtn').onclick = () => activateAssessmentTab('exercise');
$('openLessonQuizBtn').onclick = action(async () => {
  const lesson = playerLessons[activeLessonIndex];
  if (lesson) await openAssessmentView(lesson);
});
$('exitAssessmentBtn').onclick = action(async () => {
  $('assessmentView').hidden = true;
  $('player').hidden = false;
  const lesson = playerLessons[activeLessonIndex];
  if (lesson) await selectLesson(activeLessonIndex);
});

async function loadQuizForLesson(lessonId) {
  const container = $('quizQuestionsContainer');
  container.replaceChildren();
  $('quizResultBox').hidden = true;
  $('quizForm').hidden = false;

  try {
    const quiz = await api(`/courses/${current}/lessons/${lessonId}/quiz`);
    currentQuizData = quiz;
    $('noQuizBox').hidden = true;
    $('submitQuizBtn').disabled = false;

    quiz.questions.forEach((q, qi) => {
      const card = el('div', null, container);
      card.className = 'quiz-question-card';
      card.id = `quiz-q-${q.id || qi}`;

      const header = el('div', null, card);
      header.className = 'quiz-question-header';
      el('strong', `Question ${q.question_number || (qi + 1)}`, header);
      const badge = el('span', q.question_type, header);
      badge.className = 'quiz-type-badge';

      el('p', q.question_text, card).className = 'quiz-question-prompt';

      const optList = el('div', null, card);
      optList.className = 'quiz-options-list';

      q.options.forEach(opt => {
        const label = el('label', null, optList);
        label.className = 'quiz-option-label';

        const radio = el('input', null, label);
        radio.type = 'radio';
        radio.name = `question_${q.id || q.question_number}`;
        radio.value = opt;
        radio.required = true;

        el('span', opt, label);
      });
    });

    try {
      const latest = await api(`/courses/${current}/lessons/${lessonId}/quiz/result`);
      if (latest) {
        displayQuizResult(latest);
      }
    } catch (_) {}
  } catch (_) {
    currentQuizData = null;
    $('noQuizBox').hidden = false;
    $('quizForm').hidden = true;
  }
}

$('generateQuizBtn').onclick = action(async () => {
  const lesson = playerLessons[activeLessonIndex];
  if (!lesson) return;
  $('generateQuizBtn').disabled = true;
  $('generateQuizBtn').textContent = 'Generating assessments... Please wait.';
  notice(`Generating quiz & exercises for "${lesson.title}"...`);
  try {
    await api(`/courses/${current}/generate-assessments?lesson_id=${lesson.id}`, { method: 'POST' });
    notice('Assessments generated successfully!');
    await loadQuizForLesson(lesson.id);
    await loadExerciseForLesson(lesson.id);
  } finally {
    $('generateQuizBtn').disabled = false;
    $('generateQuizBtn').textContent = 'Generate Lesson Assessments';
  }
});

$('quizForm').onsubmit = action(async (e) => {
  e.preventDefault();
  const lesson = playerLessons[activeLessonIndex];
  if (!lesson || !currentQuizData) return;

  const answers = {};
  currentQuizData.questions.forEach(q => {
    const key = `question_${q.id || q.question_number}`;
    const selected = document.querySelector(`input[name="${key}"]:checked`);
    if (selected) {
      answers[q.id || q.question_number] = selected.value;
    }
  });

  if (Object.keys(answers).length < currentQuizData.questions.length) {
    throw Error('Please answer all quiz questions before submitting.');
  }

  $('submitQuizBtn').disabled = true;
  $('submitQuizBtn').textContent = 'Grading server-side...';

  try {
    const result = await api(`/courses/${current}/lessons/${lesson.id}/quiz/submit`, {
      method: 'POST',
      body: JSON.stringify({
        lesson_id: lesson.id,
        answers: answers
      })
    });
    notice(`Quiz submitted! Score: ${result.score_percentage}% (${result.passed ? 'PASSED' : 'NEEDS REVISION'})`);
    displayQuizResult(result);
  } finally {
    $('submitQuizBtn').disabled = false;
    $('submitQuizBtn').textContent = 'Submit Quiz Answers';
  }
});

function displayQuizResult(result) {
  const box = $('quizResultBox');
  box.hidden = false;

  const badge = $('quizScoreBadge');
  badge.textContent = `${Math.round(result.score_percentage)}%`;
  badge.className = 'score-badge ' + (result.passed ? '' : 'failed');

  $('quizScoreText').textContent = `${result.correct_count} of ${result.total_questions} questions correct • Status: ${result.passed ? 'PASSED (≥ 70%)' : 'NEEDS REVISION (< 70%)'}`;
  $('quizFeedbackMsg').textContent = result.recommendation_message || '';

  const reviewList = $('quizQuestionReviewList');
  reviewList.replaceChildren();

  (result.evaluations || []).forEach(ev => {
    const card = el('div', null, reviewList);
    card.className = 'question-review-card ' + (ev.is_correct ? 'correct' : 'incorrect');

    const top = el('div', null, card);
    top.className = 'quiz-question-header';
    el('strong', `Question ${ev.question_number}: ${ev.is_correct ? '✓ Correct' : '✗ Incorrect'}`, top);

    el('p', ev.question_text, card).className = 'quiz-question-prompt';

    const yourAns = el('p', null, card);
    el('strong', 'Your answer: ', yourAns);
    if (ev.selected_answer) {
      yourAns.append(document.createTextNode(ev.selected_answer));
    } else {
      el('em', '(none)', yourAns);
    }

    if (!ev.is_correct) {
      const corrAns = el('p', null, card);
      el('strong', 'Correct answer: ', corrAns);
      const corrSpan = el('span', ev.correct_answer ?? '', corrAns);
      corrSpan.style.color = '#16a34a';
      corrSpan.style.fontWeight = '600';
    }

    if (ev.explanation) {
      const exp = el('p', null, card);
      el('strong', 'Explanation: ', exp);
      exp.append(document.createTextNode(ev.explanation));
    }
  });

  box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

$('retakeQuizBtn').onclick = () => {
  $('quizResultBox').hidden = true;
  document.querySelectorAll('#quizForm input[type="radio"]').forEach(r => r.checked = false);
  $('quizQuestionsContainer').scrollIntoView({ behavior: 'smooth', block: 'start' });
};

async function loadExerciseForLesson(lessonId) {
  const box = $('exerciseDetailsBox');
  $('exerciseResultBox').hidden = true;

  try {
    const exercise = await api(`/courses/${current}/lessons/${lessonId}/exercise`);
    currentExerciseData = exercise;
    $('noExerciseBox').hidden = true;
    box.hidden = false;

    $('exerciseScenario').textContent = exercise.prompt || 'Apply the lesson concepts to complete this practical task.';

    $('exerciseDeliverables').replaceChildren();
    (exercise.deliverables || ['Working code implementation', 'Brief technical writeup']).forEach(d => {
      el('li', d, $('exerciseDeliverables'));
    });

    $('exerciseStarterCode').textContent = exercise.starter_code || '# Write your implementation here\n';

    const rubricContainer = $('exerciseRubricList');
    rubricContainer.replaceChildren();
    (exercise.rubric_criteria || []).forEach(crit => {
      const item = el('div', null, rubricContainer);
      item.className = 'rubric-item';
      el('strong', `${crit.category} (${crit.points_possible || crit.max_points || 30} pts)`, item);
      el('p', crit.criteria || crit.description || '', item);
    });
  } catch (_) {
    currentExerciseData = null;
    $('noExerciseBox').hidden = false;
    box.hidden = true;
  }
}

$('exerciseForm').onsubmit = action(async (e) => {
  e.preventDefault();
  const lesson = playerLessons[activeLessonIndex];
  if (!lesson) return;

  const text = $('exerciseSubmissionText').value.trim();
  const repo = $('exerciseRepoUrl').value.trim() || null;
  const notes = $('exerciseNotes').value.trim() || null;

  if (text.length < 10) throw Error('Solution text must be at least 10 characters.');

  $('submitExerciseBtn').disabled = true;
  try {
    const res = await api(`/courses/${current}/lessons/${lesson.id}/exercise/submit`, {
      method: 'POST',
      body: JSON.stringify({
        lesson_id: lesson.id,
        submission_text: text,
        repository_url: repo,
        notes: notes
      })
    });
    $('exerciseResultBox').hidden = false;
    $('exerciseResultMsg').textContent = res.feedback_message || 'Practical exercise submission received and logged.';
    notice('Practical exercise solution submitted successfully!');
  } finally {
    $('submitExerciseBtn').disabled = false;
  }
});

// ══════════════════════════════════════════════════════════════════════
// WBS 5.5: PROGRESS DASHBOARD & CAPSTONE PROJECT VIEW
// ══════════════════════════════════════════════════════════════════════

async function openDashboard() {
  cleanVideoResources();
  $('workspace').hidden = $('player').hidden = $('assessmentView').hidden = true;
  $('dashboardView').hidden = false;

  if (!design || playerLessons.length === 0) {
    try {
      design = await api(`/courses/${current}/outline`);
      playerLessons = [];
      if (design && design.modules) {
        design.modules.forEach((mod, mi) => {
          (mod.lessons || []).forEach((les, li) => {
            playerLessons.push({
              ...les,
              moduleId: mod.id,
              moduleIndex: mi,
              lessonIndex: li,
              moduleTitle: mod.title
            });
          });
        });
      }
    } catch (_) {}
  }

  $('dashboardCourseTitle').textContent = design ? design.course_title : 'Course Dashboard';
  $('dashboardCourseStatus').textContent = 'APPROVED';

  notice('Loading course progress...');
  await renderProgressDashboard();
}

$('openDashboard').onclick = action(openDashboard);
$('playerToDashboard').onclick = action(openDashboard);
$('exitDashboardBtn').onclick = action(async () => {
  $('dashboardView').hidden = true;
  $('workspace').hidden = false;
  await refresh();
});
$('dashboardResumeBtn').onclick = action(openPlayer);

async function renderProgressDashboard() {
  const [progressOutput, lessonsProgress, conceptMastery, recommendations] = await Promise.all([
    api(`/courses/${current}/progress`),
    api(`/courses/${current}/lessons-progress`),
    api(`/courses/${current}/mastery`),
    api(`/courses/${current}/recommendations`)
  ]);

  // 1. Overall Completion Progress
  const pct = Math.round(progressOutput.overall_completion_percentage);
  $('overallProgressFill').style.width = `${pct}%`;
  $('overallProgressText').textContent = `${progressOutput.overall_completion_percentage}% Overall Completion`;

  const completedCount = lessonsProgress.filter(lp => lp.status === 'COMPLETED').length;
  $('overallProgressLessonsCount').textContent = `${completedCount} of ${lessonsProgress.length} Lessons Completed`;

  // Render Lesson Progress list
  const lessonsList = $('dashboardLessonsList');
  lessonsList.replaceChildren();

  lessonsProgress.forEach((lp, index) => {
    const item = el('div', null, lessonsList);
    item.className = 'dashboard-lesson-item';

    const info = el('div', null, item);
    const lesObj = playerLessons.find(pl => pl.id === lp.lesson_id) || { title: `Lesson ${index + 1}` };
    el('strong', `${index + 1}. ${lesObj.title}`, info);

    const meta = el('div', null, info);
    meta.style.fontSize = '12px';
    meta.style.color = '#64748b';
    meta.textContent = `Video: ${lp.video_completed ? '✓ Watched' : '○ Pending'} • Quiz: ${lp.quiz_completed ? '✓ Passed' : '○ Pending'}`;

    const right = el('div', null, item);
    right.style.display = 'flex';
    right.style.alignItems = 'center';
    right.style.gap = '10px';

    const pill = el('span', lp.status, right);
    pill.className = 'status-pill';
    if (lp.status === 'COMPLETED') pill.style.background = '#dcfce7', pill.style.color = '#15803d';
    else if (lp.status === 'IN_PROGRESS') pill.style.background = '#e0f2fe', pill.style.color = '#0369a1';
    else pill.style.background = '#f1f5f9', pill.style.color = '#64748b';

    const jumpBtn = el('button', 'Open in Player', right);
    jumpBtn.type = 'button';
    jumpBtn.className = 'secondary-btn';
    jumpBtn.style.fontSize = '12px';
    jumpBtn.style.padding = '4px 10px';
    jumpBtn.onclick = action(async () => {
      await openPlayer();
      await selectLesson(index);
    });
  });

  // 2. Concept Mastery Breakdown
  const masteryList = $('conceptMasteryList');
  masteryList.replaceChildren();

  if (!conceptMastery.length) {
    el('p', 'No concept mastery records yet. Complete lesson quizzes to establish mastery.', masteryList);
  } else {
    conceptMastery.forEach(cm => {
      const card = el('div', null, masteryList);
      card.className = 'concept-mastery-item';

      const row = el('div', null, card);
      row.style.display = 'flex';
      row.style.justifyContent = 'space-between';
      row.style.marginBottom = '6px';

      el('strong', cm.concept_name, row);
      const score = Math.round(cm.score_percentage);
      const scoreLabel = el('span', `${score}%`, row);
      scoreLabel.style.fontWeight = '700';
      scoreLabel.style.color = score >= 70 ? '#16a34a' : '#d97706';

      const barBg = el('div', null, card);
      barBg.className = 'readiness-bar-container';
      const fill = el('div', null, barBg);
      fill.className = 'readiness-fill';
      fill.style.width = `${Math.min(100, Math.max(0, score))}%`;
      fill.style.background = score >= 70 ? '#16a34a' : '#f59e0b';

      const tag = el('span', cm.needs_revision ? '⚠️ Needs Revision (< 70%)' : (score >= 70 ? '✓ Mastered' : '○ In Progress'), card);
      tag.style.fontSize = '11px';
      tag.style.color = cm.needs_revision ? '#b45309' : (score >= 70 ? '#15803d' : '#64748b');
      tag.style.fontWeight = '600';
    });
  }

  // 3. Explainable Revision Recommendations
  const revList = $('revisionList');
  revList.replaceChildren();

  if (!recommendations.length) {
    const card = el('div', null, revList);
    card.className = 'callout-box success';
    el('strong', '✓ No remedial revision required!', card);
    el('p', 'All assessed concepts are above the 70% passing threshold or pending first evaluation.', card);
  } else {
    recommendations.forEach(rec => {
      const card = el('div', null, revList);
      card.className = 'revision-card';

      const head = el('div', null, card);
      head.style.display = 'flex';
      head.style.justifyContent = 'space-between';
      head.style.alignItems = 'center';
      head.style.marginBottom = '8px';

      el('strong', `Review: ${rec.trigger_concept}`, head);
      const scoreTag = el('span', `Score: ${rec.trigger_quiz_score}%`, head);
      scoreTag.style.background = '#fee2e2';
      scoreTag.style.color = '#b91c1c';
      scoreTag.style.padding = '2px 8px';
      scoreTag.style.borderRadius = '4px';
      scoreTag.style.fontSize = '12px';
      scoreTag.style.fontWeight = '700';

      el('p', rec.reason, card);

      const footer = el('div', null, card);
      footer.style.display = 'flex';
      footer.style.justifyContent = 'space-between';
      footer.style.alignItems = 'center';
      footer.style.marginTop = '10px';

      el('span', `Recommended Lesson: ${rec.lesson_title}`, footer).style.fontSize = '13px';

      const revBtn = el('button', 'Review This Lesson →', footer);
      revBtn.type = 'button';
      revBtn.className = 'primary-btn';
      revBtn.style.fontSize = '13px';
      revBtn.style.padding = '6px 14px';
      revBtn.onclick = action(async () => {
        await openPlayer();
        const targetIdx = playerLessons.findIndex(pl => pl.id === rec.lesson_id);
        if (targetIdx !== -1) await selectLesson(targetIdx);
      });
    });
  }
}
