import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/600.css";
import "./styles.css";
import { render } from "preact";
import { App } from "./components/App";

render(<App />, document.getElementById("app")!);
