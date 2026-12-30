// What practice changes: 200 test scenes, five tries on each, before and after. One dot is one scene.
const $ = (id) => document.getElementById(id);

const LESSONS = {
  small: {
    base: "It has learned from 40 demonstrations. Most scenes are a matter of luck: solved once, missed the next time.",
    own_1: "It has learned from its own rescues. This one round brings the most: twice as many scenes always work.",
    own_2: "The second round adds little.",
    own_3: "So does the third. What is left are scenes that it cannot solve by itself, or only by luck.",
    shown_1: "As many new episodes as in round 1, but a demonstrator has solved the scenes, not the robot. Now even the pink ones are gone.",
  },
  square: {
    base: "It has learned from 60 demonstrations by people. Most scenes are a matter of luck here, too.",
    own_1: "One round of practice doubles the scenes that always work. The pink ones stay.",
    own_2: "The second round adds little.",
    own_3: "The third one adds nothing. The robot has become surer, but it still cannot do what it never could.",
    shown_1: "300 demonstrations instead of 60. They reach the pink scenes, too.",
  },
};
const NOTES = {
  small: "Click a dot to watch the scene live. This is one of ten trainings, the one nearest to the average.",
  square: "Policies that see the positions of robot and nut. In the retries, a learned scorer picked the actions; without it, the first round brings the same. Of three trainings, this is the first.",
};

export async function practice(results, open) {
  const told = await results;
  const grid = $("dots");
  const now = { task: "small", policy: "base" };
  const dots = told.scenes.map((scene, n) => {
    const dot = document.createElement("button");
    dot.type = "button";
    dot.addEventListener("click", () => {
      if (now.task !== "small") return;
      const chosen = told.tasks.small.order[n];
      $("stage").scrollIntoView({ behavior: "smooth", block: "center" });
      open(told.scenes[chosen], now.policy);
    });
    grid.append(dot);
    return dot;
  });

  function draw() {
    const { order, policies } = told.tasks[now.task];
    const seg = $("round");
    if (seg.dataset.task !== now.task) {
      seg.dataset.task = now.task;
      seg.replaceChildren(
        ...Object.entries(policies).map(([key, { name }]) => {
          const button = document.createElement("button");
          button.type = "button";
          button.textContent = name;
          button.dataset.key = key;
          button.addEventListener("click", () => {
            now.policy = key;
            draw();
          });
          return button;
        }),
      );
    }
    for (const button of seg.children) button.classList.toggle("is-on", button.dataset.key === now.policy);
    for (const button of $("task").children) button.classList.toggle("is-on", button.dataset.task === now.task);
    const { solved, average } = policies[now.policy];
    const count = [0, 0, 0];
    order.forEach((scene, n) => {
      const times = solved[scene];
      count[times === 0 ? 0 : times === 5 ? 2 : 1]++;
      dots[n].dataset.times = times;
      dots[n].disabled = now.task !== "small";
      dots[n].setAttribute("aria-label", `scene ${scene + 1}: solved ${times} of 5 times`);
      dots[n].title = `solved ${times} of 5 times`;
    });
    ["never", "sometimes", "always"].forEach((key, k) => ($(key).textContent = count[k]));
    $("rate").textContent = `${((100 * solved.reduce((a, b) => a + b)) / solved.length / 5).toFixed(0)}`;
    $("lesson").textContent = LESSONS[now.task][now.policy];
    $("dots-note").textContent = `${NOTES[now.task]} All of them together, for the policy shown: ${average.solved.toFixed(0)} % of the tries succeed, ${average.never.toFixed(0)} % of the scenes are never solved, ${average.always.toFixed(0)} % always.`;
  }
  for (const button of $("task").children)
    button.addEventListener("click", () => {
      now.task = button.dataset.task;
      if (!(now.policy in told.tasks[now.task].policies)) now.policy = "base";
      draw();
    });
  draw();
}
