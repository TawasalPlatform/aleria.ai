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
            cudaPackages_12_2.cudatoolkit.lib
            cudaPackages_12_2.cudatoolkit.out
          ];
        };
        stdenv = pkgs.gcc11Stdenv;
      in
      rec {
        devShell = with pkgs; mkShell.override { inherit stdenv; } {
          nativeBuildInputs = [ cmake pkg-config ninja ];
          buildInputs = [ just python3 poetry ninja cudatoolkit_joined llama-cpp ];

          LD_LIBRARY_PATH = lib.makeLibraryPath [ gcc12Stdenv.cc.cc glibc ];
          CUDA_PATH = cudatoolkit_joined;

          TRITON_PTXAS_PATH="${cudatoolkit_joined}/bin/ptxas";

          OPENAI_API_KEY = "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";
        };
        formatter = nixpkgs.legacyPackages.${system}.nixpkgs-fmt;
      });
}
