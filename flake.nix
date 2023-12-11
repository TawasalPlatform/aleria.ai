{
  description = "aleria flake";

  inputs = {
    nixpkgs.url = "nixpkgs/release-23.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    with flake-utils.lib; eachSystem [ system.x86_64-linux system.aarch64-linux system.aarch64-darwin ] (system:
      let
        pkgs = import nixpkgs { inherit system; };
      in
      rec {
        devShell = with pkgs; mkShell {
          buildInputs = [ just python3 poetry ];
          LD_LIBRARY_PATH = "${stdenv.cc.cc.lib}/lib";
        };
        formatter = nixpkgs.legacyPackages.${system}.nixpkgs-fmt;
      });
}
