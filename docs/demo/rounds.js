// What practice changes: 200 test scenes of the study, five tries on each, before and after. One dot is one scene.
const $ = (id) => document.getElementById(id);

const ABOUT = {
  square: {
    before: "It has learned from 60 demonstrations. Most scenes are a matter of luck: solved once, missed the next time.",
    "round 1": "It has practised in 300 scenes. Twice as many test scenes now always work. The pink ones stay.",
    "round 2": "The second round adds little. Its tries are more alike now, so there is less to learn from them.",
    "round 3": "The third one adds nothing. The robot has become surer, not more able: what never worked still does not.",
  },
  transport: {
    before: "It has learned from 300 demonstrations, and here, too, most scenes are a matter of luck.",
    "round 1": "After one round, more than twice as many scenes always work. On this task, the few pink ones nearly vanish, too.",
  },
};

export function rounds(tasks) {
  const grid = $("dots");
  const now = { task: "square", policy: "before" };
  const dots = Array.from({ length: 200 }, () => grid.appendChild(document.createElement("i")));

  function draw() {
    const { order, policies } = tasks[now.task];
    if (!policies[now.policy]) now.policy = "before";
    $("round").replaceChildren(
      ...Object.keys(policies).map((name) => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = name;
        button.classList.toggle("is-on", name === now.policy);
        button.addEventListener("click", () => ((now.policy = name), draw()));
        return button;
      }),
    );
    for (const button of $("task").children) button.classList.toggle("is-on", button.dataset.task === now.task);
    const { solved, average, trainings, apart } = policies[now.policy];
    const count = [0, 0, 0];
    order.forEach((scene, n) => {
      const times = solved[scene];
      count[times === 0 ? 0 : times === 5 ? 2 : 1]++;
      dots[n].dataset.times = times;
      dots[n].title = `solved ${times} of 5 times`;
    });
    ["never", "sometimes", "always"].forEach((name, k) => ($(name).textContent = count[k]));
    $("apart-line").hidden = !apart;
    $("apart").textContent = apart?.toFixed(1) ?? "";
    $("rate").textContent = ((100 * solved.reduce((a, b) => a + b)) / solved.length / 5).toFixed(0);
    $("lesson").textContent = ABOUT[now.task][now.policy];
    $("trainings").textContent = trainings > 1 ? `The dots are the first of ${trainings} trainings. On average, ${average.solved.toFixed(0)} % of the tries succeed, ${average.never.toFixed(0)} % of the scenes are never solved and ${average.always.toFixed(0)} % always.` : "";
  }
  for (const button of $("task").children) button.addEventListener("click", () => ((now.task = button.dataset.task), draw()));
  draw();
}
