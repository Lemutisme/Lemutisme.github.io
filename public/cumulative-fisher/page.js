// Table 24, Qwen2.5-7B-Instruct, one Countdown checkpoint.
// For each metric, the order is uniform interpolation, then CFP.
const results = {
  25: { scores: [[40.04,46.77], [70.66,72.02], [51.00,46.80], [60.63,67.14]], template: [12.2,0.0] },
  50: { scores: [[22.95,43.33], [69.40,71.70], [54.40,52.30], [73.90,64.40]], template: [81.6,7.2] },
  75: { scores: [[13.81,26.69], [66.90,70.72], [55.70,54.10], [70.47,71.99]], template: [97.6,71.1] }
};

const choices = document.querySelector('#choices');
const rows = document.querySelectorAll('#scores .row');
const readout = document.querySelector('#readout');
function updateChart() {
  const distance = choices.querySelector('input:checked').value;
  const { scores, template } = results[distance];
  const values = [template, ...scores];
  rows.forEach((row, i) => {
    row.querySelectorAll('.bars > div').forEach((bar, j) => {
      const value = values[i][j].toFixed(i === 0 ? 1 : 2) + '%';
      bar.classList.toggle('inside', values[i][j] >= 71);
      bar.style.setProperty('--v', value);
      const method = j === 0 ? 'Uniform interpolation' : 'CFP';
      bar.querySelector('span').textContent = value;
      bar.setAttribute('role', 'img');
      bar.setAttribute('aria-label', method + ', ' + row.querySelector('b').textContent.slice(0, -2) + ' ' + value);
    });
  });
  function difference(pair) {
    const gap = pair[1] - pair[0];
    return Math.abs(gap).toFixed(2) + ' points ' + (gap > 0 ? 'higher' : 'lower');
  }
  readout.textContent = 'At ' + distance + '% distance, CFP scores ' + difference(scores[0]) +
    ' on IFEval and ' + difference(scores[3]) + ' on MMLU than uniform interpolation.';
}
choices.hidden = false;
choices.addEventListener('change', updateChart);
window.addEventListener('pageshow', updateChart);
updateChart();

const copy = document.querySelector('#copy');
const status = document.querySelector('#status');
let timer;
copy.hidden = false;
copy.addEventListener('click', async () => {
  clearTimeout(timer);
  const citation = document.querySelector('#citation');
  try {
    await navigator.clipboard.writeText(citation.textContent.trim() + '\n');
    copy.textContent = 'Copied';
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(citation);
    selection.removeAllRanges();
    selection.addRange(range);
    copy.textContent = 'Selected — copy manually';
  }
  status.textContent = copy.textContent;
  timer = setTimeout(() => {
    copy.textContent = 'Copy BibTeX';
    status.textContent = '';
  }, 2500);
});
