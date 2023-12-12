{
  description = "aleria flake";

  inputs = {
    nixpkgs.url = "nixpkgs/release-23.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    with flake-utils.lib; eachSystem [ system.x86_64-linux system.aarch64-linux system.aarch64-darwin ] (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config.allowUnfree = true;
        };
        cudatoolkit_joined = with pkgs; symlinkJoin {
          name = "${cudaPackages.cudatoolkit.name}-merged";
          paths = [
            cudaPackages.cudatoolkit.lib
            cudaPackages.cudatoolkit.out
          ] ++ lib.optionals (lib.versionOlder cudaPackages.cudatoolkit.version "11") [
            # for some reason some of the required libs are in the targets/x86_64-linux
            # directory; not sure why but this works around it
            "${cudaPackages.cudatoolkit}/targets/${stdenv.system}"
          ];
        };
      in
      rec {
        devShell = with pkgs; mkShell {
          nativeBuildInputs = [ cmake pkg-config ninja ];
          buildInputs = [ just python3 poetry ninja cudatoolkit_joined ];
          LD_LIBRARY_PATH = "${stdenv.cc.cc.lib}/lib";
        };
        formatter = nixpkgs.legacyPackages.${system}.nixpkgs-fmt;
      });
}
