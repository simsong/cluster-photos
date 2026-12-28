"use strict";

const get = id => document.getElementById(id);
const groups = [...document.querySelectorAll(".group")];
const photos = groups.flatMap(group => [...group.querySelectorAll(".photo")]);
const photosById = new Map(photos.map(photo => [photo.dataset.id, photo]));
const run = document.body.dataset.run;
const storageKey = "cluster-review-" + run;
let review = {run, c: {}, x: {}};
try {
  const saved = JSON.parse(localStorage.getItem(storageKey));
  if (saved?.run === run && saved.c && saved.x) review = saved;
} catch {
  // Opening the generated HTML directly can limit browser storage.
}

let index = 0;
let all = false;
let previousReview = null;

function save() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(review));
  } catch {
    // Export is still available when browser storage is disabled.
  }
}

function remember() {
  previousReview = {review: structuredClone(review), index, all};
}

function actionFor(photo, decisions) {
  const action = decisions.x[photo.dataset.id] || decisions.c[photo.closest(".group").dataset.group] || "keep";
  if (action === "dedupe") {
    const keeper = photosById.get(photo.dataset.keeper);
    return keeper && actionFor(keeper, decisions) === "keep" ? "delete" : "keep";
  }
  return action === "each" ? "keep" : action;
}

function markedPhotos(decisions = review) {
  return photos.flatMap(photo => {
    const action = actionFor(photo, decisions);
    return action === "keep" ? [] : [{photo, action}];
  });
}

function paintGroup(group) {
  const action = review.c[group.dataset.group] || "keep";
  group.querySelector('[data-action="group"]').value = action;
  const figures = [...group.querySelectorAll(".photo")];
  const showChoices = group.dataset.individual === "true" ||
    (group.dataset.individual !== "false" && (action === "each" || figures.some(photo => review.x[photo.dataset.id])));
  for (const photo of figures) {
    const select = photo.querySelector("select");
    select.value = review.x[photo.dataset.id] || "";
    photo.querySelector(".override").hidden = !showChoices;
    const state = photo.querySelector(".photo-state");
    const mark = actionFor(photo, review);
    state.hidden = mark === "keep";
    state.textContent = mark === "delete" ? "Marked for removal" : "Marked for move";
  }
}

function render(repaint = false) {
  document.body.classList.toggle("all-view", all);
  get("all-groups").textContent = all ? "Back to guided review" : "See all groups";
  get("all-groups").setAttribute("aria-pressed", String(all));
  get("all-groups").hidden = !groups.length;
  get("title").textContent = all ? "All photo groups" : "Review similar photos";
  document.querySelector(".all-description").hidden = !all;
  document.querySelector(".progress-block").hidden = all || !groups.length;
  get("progress-label").textContent = `Group ${index + 1} of ${groups.length}`;
  get("progress").value = index + 1;
  get("previous").hidden = all || index === 0;
  get("all-dedupe").hidden = !groups.some(group => Number(group.dataset.copies));
  groups.forEach((group, i) => {
    group.hidden = !all && i !== index;
    if (repaint) paintGroup(group);
  });
  const count = markedPhotos().length;
  get("marks").textContent = `${count} ${count === 1 ? "photo" : "photos"} marked`;
  get("undo").disabled = !previousReview;
}

function updateReview(change) {
  remember();
  change();
  save();
  render(true);
}

function focusTitle() {
  get("title").focus({preventScroll: true});
  window.scrollTo(0, 0);
}

function advance() {
  if (all) return;
  if (index + 1 < groups.length) {
    index += 1;
    render();
    focusTitle();
  } else {
    showSummary();
  }
}

const reviewDialog = get("review-dialog");

function openReview(title, description, entries, confirmLabel, confirm) {
  get("review-title").textContent = title;
  get("review-description").textContent = description;
  get("review-files").replaceChildren(...entries.map(({photo, action}) => {
    const item = document.createElement("li");
    item.textContent = `${action === "delete" ? "Remove" : "Move to Documents"} · ${photo.dataset.path}`;
    return item;
  }));
  const button = get("review-confirm");
  button.hidden = !confirm;
  button.textContent = confirmLabel || "";
  button.onclick = confirm ? () => {
    reviewDialog.close();
    confirm();
  } : null;
  reviewDialog.showModal();
}

function showSummary() {
  const entries = markedPhotos();
  const shown = new Set(groups.map(group => group.dataset.group));
  const hiddenMarks = Object.keys(review.c).some(k => !shown.has(k)) ||
    Object.keys(review.x).some(id => !photosById.has(id));
  const description = hiddenMarks
    ? "Saved choices also exist for photos outside this view. Regenerate the page with more groups to review them before applying."
    : entries.length ? "Review the files below before saving your choices. Your photos are unchanged."
      : "There are no photos marked for removal or moving.";
  openReview("Review marked photos", description, entries, "Save review", downloadReview);
}

function downloadReview() {
  const url = URL.createObjectURL(new Blob([JSON.stringify(review, null, 2) + "\n"], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = "review.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function suggestRemovals(candidates) {
  const proposed = structuredClone(review);
  for (const group of candidates) proposed.c[group.dataset.group] = "dedupe";
  const entries = candidates.flatMap(group => [...group.querySelectorAll(".photo")].flatMap(photo =>
    photo.dataset.keeper && !review.x[photo.dataset.id] && actionFor(photo, proposed) === "delete"
      ? [{photo, action: "delete"}] : []));
  openReview("Suggested removals", entries.length
    ? "Mark the smaller copies listed below. Individual photo choices still take priority."
    : "Your current choices leave no eligible smaller copies to mark.",
  entries, entries.length === 1 ? "Mark 1 photo for removal" : `Mark ${entries.length} photos for removal`,
  entries.length ? () => {
    const affected = new Set(entries.map(({photo}) => photo.closest(".group").dataset.group));
    updateReview(() => {
      for (const key of affected) review.c[key] = "dedupe";
    });
    if (candidates.length === 1 && candidates[0] === groups[index]) advance();
  } : null);
}

get("all-groups").onclick = () => {
  all = !all;
  render();
  focusTitle();
};
get("previous").onclick = () => {
  index = Math.max(0, index - 1);
  render();
  focusTitle();
};
get("undo").onclick = () => {
  ({review, index, all} = previousReview);
  previousReview = null;
  save();
  render(true);
  focusTitle();
};
get("review").onclick = showSummary;
get("review-close").onclick = () => reviewDialog.close();
get("all-dedupe").onclick = () => suggestRemovals(groups.filter(group =>
  Number(group.dataset.copies) && (!review.c[group.dataset.group] || review.c[group.dataset.group] === "keep")));
get("copy").onclick = async () => {
  const output = get("json");
  get("json-label").hidden = output.hidden = false;
  output.value = JSON.stringify(review);
  output.focus();
  output.select();
  try {
    await navigator.clipboard.writeText(output.value);
    get("export-status").textContent = "Review JSON copied.";
  } catch {
    get("export-status").textContent = "Copy the selected text to save your review.";
  }
};

get("groups").addEventListener("click", event => {
  const button = event.target.closest("button");
  if (!button) return;
  const group = button.closest(".group");
  const key = group.dataset.group;
  switch (button.dataset.action) {
    case "suggest":
      suggestRemovals([group]);
      break;
    case "keep":
      if (review.c[key] || [...group.querySelectorAll(".photo")].some(photo => review.x[photo.dataset.id])) {
        updateReview(() => {
          delete review.c[key];
          for (const photo of group.querySelectorAll(".photo")) delete review.x[photo.dataset.id];
          delete group.dataset.individual;
        });
      }
      advance();
      break;
    case "skip":
      advance();
      break;
    case "individual": {
      const first = group.querySelector(".override");
      group.dataset.individual = String(first.hidden);
      paintGroup(group);
      if (!first.hidden) first.querySelector("select").focus();
      break;
    }
    default:
      if (button.classList.contains("zoom")) openZoom(button.closest(".photo"));
  }
});

get("groups").addEventListener("change", event => {
  const {target} = event;
  const group = target.closest(".group");
  if (target.dataset.action === "group") {
    updateReview(() => {
      const key = group.dataset.group;
      if (target.value === "keep") delete review.c[key];
      else review.c[key] = target.value;
      if (target.value === "each") group.dataset.individual = "true";
    });
  } else if (target.dataset.action === "photo") {
    updateReview(() => {
      const id = target.closest(".photo").dataset.id;
      if (target.value) review.x[id] = target.value;
      else delete review.x[id];
    });
  }
});

const zoomDialog = get("zoom-dialog");
const zoomImage = get("zoom-image");
const zoomStatus = get("zoom-status");
let currentPhoto;

function openZoom(photo) {
  currentPhoto = photo;
  zoomStatus.hidden = false;
  zoomStatus.textContent = "Loading full-size photo…";
  zoomImage.hidden = true;
  delete zoomImage.dataset.preview;
  zoomImage.alt = photo.querySelector("figcaption").textContent;
  zoomImage.dataset.fallback = photo.querySelector("img")?.getAttribute("src") || "";
  get("zoom-caption").textContent = `${photo.dataset.path} · ${photo.dataset.dims}`;
  zoomImage.src = location.protocol.startsWith("http") ? "photo/" + photo.dataset.id : photo.dataset.full;
  if (!zoomDialog.open) zoomDialog.showModal();
}

zoomImage.onload = () => {
  zoomImage.hidden = false;
  if (!zoomImage.dataset.preview) zoomStatus.hidden = true;
};
zoomImage.onerror = () => {
  const fallback = zoomImage.dataset.fallback;
  zoomImage.dataset.fallback = "";
  if (fallback) {
    zoomImage.dataset.preview = "true";
    zoomStatus.textContent = "Full-size photo unavailable. Showing the preview.";
    zoomImage.src = fallback;
  } else {
    zoomStatus.textContent = "Photo unavailable.";
  }
};

function stepPhoto(offset) {
  const siblings = [...currentPhoto.parentElement.children];
  const next = (siblings.indexOf(currentPhoto) + offset + siblings.length) % siblings.length;
  openZoom(siblings[next]);
}
get("zoom-prev").onclick = () => stepPhoto(-1);
get("zoom-next").onclick = () => stepPhoto(1);
get("zoom-close").onclick = () => zoomDialog.close();
zoomDialog.addEventListener("keydown", event => {
  if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
    event.preventDefault();
    stepPhoto(event.key === "ArrowRight" ? 1 : -1);
  }
});

render(true);
