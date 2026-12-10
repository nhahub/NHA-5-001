/* Owner-scoped activity rendering; late responses cannot replace another course. */
let activityEpoch = 0;
async function refreshActivity(courseId) {
  const epoch = ++activityEpoch;
  $('activitySummary').textContent = 'Loading activity...';
  $('activityJobs').replaceChildren(); $('activityRuns').replaceChildren();
  try {
    const data = await api(`/courses/${courseId}/activity`);
    if (epoch !== activityEpoch || current !== courseId) return;
    renderActivity(data);
  } catch (error) {
    if (epoch === activityEpoch && current === courseId)
      $('activitySummary').textContent = 'Activity is unavailable. Use Refresh activity to retry.';
  }
}
function renderActivity(data) {
  const labels = {not_started:'No generation activity yet.', generating:'Generation is in progress.',
    needs_review:'Recent output needs review.',
    completed:'Recent generation completed.', failed:'Recent generation failed. Review the details before retrying.',
    cancelled:'Recent generation was cancelled.'};
  $('activitySummary').textContent = labels[data.status] || 'Activity status unavailable.';
  $('activityJobs').replaceChildren(); $('activityRuns').replaceChildren();
  for (const job of data.jobs || []) {
    const row = el('li', `${job.type.replaceAll('_', ' ')}: ${job.status.replaceAll('_', ' ')} · ${job.completed_units}/${job.total_units}`, $('activityJobs'));
    if (job.stage) el('p', job.stage.replaceAll('_', ' '), row);
    if (job.error) el('p', job.error, row);
  }
  for (const run of (data.runs || []).slice(0,10)) {
    const row = el('li', `${run.role}: ${run.status.replaceAll('_', ' ')} · ${run.provider} / ${run.model}`, $('activityRuns'));
    if (run.content_version != null) el('p', `Lesson content version ${run.content_version}`, row);
    if (run.error) el('p', run.error, row);
    if (run.fallback_used) el('p', `Fallback used: ${run.fallback_reason || 'Alternative generation path.'}`, row);
    for (const review of (data.reviews || []).filter(review => review.run_id === run.id))
      el('p', `Review: ${review.decision.replaceAll('_',' ')} · ${review.finding_count} findings`, row);
  }
}
$('refreshActivity').onclick = () => { if (current) refreshActivity(current); };
