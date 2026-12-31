let page = 0, payments = [], chosen, checked = {}, turn = 0;
const euro = v => "€" + num(v, 2), clock = h => `${String(Math.floor(h)).padStart(2, "0")}:${String(Math.floor(h % 1 * 60)).padStart(2, "0")}`;

function paint() {
  $("#list").innerHTML = payments.map(p => {
    const c = checked[p.id];
    return `<li><button data-id="${p.id}" aria-pressed="${p.id === chosen}" class="${c ? c.blocked ? "bad" : "ok" : ""}"><i>${c ? c.blocked ? "✕" : "✓" : "?"}</i><span>${t("payment")} <small>${clock(p.hour)}</small></span><b>${euro(p.amount)}</b></button></li>`;
  }).join("");
  const c = checked[chosen], p = payments.find(x => x.id === chosen);
  $("#card").className = c ? c.blocked ? "blocked" : "passed" : "";
  $("#sum").textContent = p ? euro(p.amount) : "";
  $("#verdict").textContent = c ? t(c.blocked ? "blocked" : "passed") : "";
  $("#truth").className = c && c.blocked !== c.fraud ? "wrong" : "";
  $("#truth").textContent = c ? t(`truth_${c.blocked ? "blocked" : "passed"}_${c.fraud ? "fraud" : "fine"}`) : "";
}

async function check(id) {
  const mine = ++turn;
  checked[id] ??= await api(`api/check/${id}`);
  if (mine === turn) { chosen = id; paint(); }
}

async function load() {
  const feed = await api(`api/payments?page=${page}`);
  payments = feed.payments; checked = {}; chosen = null; paint();
  await check(feed.open); // the page starts with an answer
}

$("#list").onclick = async e => { const b = e.target.closest("button"); if (b) { await check(+b.dataset.id); $(`[data-id="${b.dataset.id}"]`).focus({ preventScroll: true }); } };
$("#next").onclick = () => { page++; load(); };
start(() => payments.length ? paint() : load());
