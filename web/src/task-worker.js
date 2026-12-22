import { createTasks } from "./tasks.js";

let tasks;

self.onmessage = ({ data: message }) => {
  try {
    if (message.data) { tasks = createTasks(message.data); return; }
    self.postMessage({ result: tasks[message.name](message.args) });
  } catch (error) {
    self.postMessage({ error: String(error?.stack || error) });
  }
};
